#!/usr/bin/env python3
"""递归给第一个目录的 WAV/FLAC 混入第二个目录的背景音，直接覆盖原文件。

python3 -u Data-Scripts/mix_background_inplace.py 主音频目录 静音背景目录

依赖 numpy、soundfile、scipy。沿用 Code-Switch 的低音量混音配方。
不留原声备份。请勿删除主目录的 .background_mix.sqlite3，续跑使用相同的目录。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import closing
import hashlib
import io
from itertools import islice
import os
from pathlib import Path
import random
import sqlite3
import stat
from uuid import uuid4

import numpy as np
import soundfile as sf

from merge_codeswitch_background import SEED, SNR_DB, add_background, noise_track, rms

WORKERS = 32
JOURNAL = ".background_mix.sqlite3"
EXTENSIONS = {".wav", ".flac"}
FORMATS = {"WAV", "WAVEX", "RF64", "FLAC"}
SUBTYPES = {"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}


def scan(root):
    paths = []
    for path in root.rglob("*"):
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError(f"请移除音频软链接后再运行，{path}")
        paths.append(path)
    if not paths:
        raise ValueError(f"没有找到 WAV 或 FLAC，{root}")
    return sorted(paths)


def signature(path):
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"拒绝替换链接或非普通文件，{path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode


def prepare(job):
    """子进程只写同目录临时文件，原文件由主进程在断点落盘后替换。"""
    number, path, bed, tmp, previous = job
    try:
        stamp = signature(path)
        data = path.read_bytes()
        before = hashlib.sha256(data).digest()
        if previous:
            if before == previous[1]:
                return "done", None
            if before != previous[0]:
                raise ValueError("与记录中的原声和混音均不同，拒绝再次叠加")
        # libsndfile 可能按照实际剩余数据缩短帧数，单看 len(src) 检不出截断。
        if data[:4] in (b"RIFF", b"RIFX") and data[8:12] == b"WAVE":
            endian = "little" if data[:4] == b"RIFF" else "big"
            if int.from_bytes(data[4:8], endian) + 8 > len(data):
                raise ValueError("WAV 实际长度小于文件头声明，拒绝覆盖")
        with sf.SoundFile(io.BytesIO(data)) as src:
            fmt, subtype, rate = src.format, src.subtype, src.samplerate
            if fmt not in FORMATS or subtype not in SUBTYPES:
                raise ValueError(f"不支持原地重编码 {fmt}/{subtype}")
            audio = src.read(dtype="float64", always_2d=True)
            if not len(audio) or len(audio) != len(src) or not np.isfinite(audio).all():
                raise ValueError("空文件、解码不完整或采样值无效")
        try:
            noise = noise_track(bed, len(audio), rate, random.Random(SEED + number))
        except (ValueError, RuntimeError, OSError) as exc:
            return "bad_bed", str(exc)
        add_background(audio, rate, noise, rms(noise))
        if not np.isfinite(audio).all():
            raise ValueError("混音结果包含无效采样值")
        with tmp.open("x+b") as stream:
            sf.write(stream, audio, rate, format=fmt, subtype=subtype)
            stream.flush()
            os.fsync(stream.fileno())
        with sf.SoundFile(str(tmp)) as check:
            if (check.format, check.subtype, check.samplerate) != (fmt, subtype, rate):
                raise ValueError("混音后格式不匹配")
            decoded = check.read(dtype="float64", always_2d=True)
            if decoded.shape != audio.shape or not np.isfinite(decoded).all():
                raise ValueError("混音后长度、声道或采样值异常")
            if np.max(np.abs(decoded - audio)) > 1 / 32768 + 1e-7:
                raise ValueError("写入后采样超出允许误差")
        tmp.chmod(stat.S_IMODE(stamp[-1]))
        return "ready", (stamp, before, hashlib.sha256(tmp.read_bytes()).digest())
    except Exception as exc:
        raise RuntimeError(f"主音频 {path}，{exc}") from exc


def apply_batch(conn, root, jobs, pool):
    futures = [pool.submit(prepare, job) for job in jobs]
    wait(futures)
    results = [future.result() for future in futures]
    ready, bad = [], {}
    for job, (status, detail) in zip(jobs, results):
        number, path, bed, tmp, _ = job
        if status == "bad_bed":
            bad[number] = detail
        elif status == "ready":
            stamp, before, after = detail
            ready.append((path, tmp, stamp))
            conn.execute("INSERT OR REPLACE INTO mixes VALUES (?, ?, ?, ?)",
                         (str(path.relative_to(root)), before, after, str(bed)))
    # 即使在 commit 和 replace 之间掉电，重启后也能按内容区分原声和已完成文件。
    conn.commit()
    for path, tmp, stamp in ready:
        if signature(path) != stamp:
            raise ValueError(f"处理期间原音频被修改，停止覆盖 {path}")
        os.replace(tmp, path)
    return len(ready), bad


def shuffled_beds(beds, invalid):
    """每轮随机打乱，用完一轮再复用，坏背景从后续分配中移除。"""
    rng = random.Random(SEED)
    while True:
        rng.shuffle(beds)
        for bed in beds:
            if bed not in invalid:
                yield bed
        beds = [bed for bed in beds if bed not in invalid]
        if not beds:
            raise ValueError("没有可用的背景音，检查静音文件是否全部为零或损坏")


def run(audio_dir, background_dir, workers=WORKERS):
    root = Path(audio_dir).resolve(strict=True)
    bg = Path(background_dir).resolve(strict=True)
    if not root.is_dir() or not bg.is_dir() or workers < 1:
        raise ValueError("需要两个目录且进程数至少为 1")
    if root == bg or root in bg.parents or bg in root.parents:
        raise ValueError("主音频和背景目录不能相同或互相包含")
    files, beds = scan(root), scan(bg)
    workers = min(workers, len(files))
    print(f"[原地混音] 主音频 {len(files):,} 条，背景 {len(beds):,} 条，"
          f"{workers} 进程，目标信噪比 {SNR_DB} dB，覆盖原文件且不留备份", flush=True)
    invalid = set()
    choices = shuffled_beds(beds, invalid)
    mixed = skipped = 0
    journal = root / JOURNAL
    if journal.is_symlink():
        raise ValueError(f"断点文件不能为软链接，{journal}")
    with closing(sqlite3.connect(str(journal), timeout=0)) as conn:
        # 持有整个任务的独占锁，防止两个任务同时对同一目录混音。
        conn.execute("PRAGMA locking_mode=EXCLUSIVE")
        conn.execute("BEGIN EXCLUSIVE")
        conn.execute("CREATE TABLE IF NOT EXISTS mixes "
                     "(path TEXT PRIMARY KEY, original BLOB, mixed BLOB, background TEXT)")
        conn.commit()
        with ProcessPoolExecutor(workers) as pool:
            stream = enumerate(files)
            next_log = 1000
            while group := list(islice(stream, 4 * workers)):
                pending = []
                for number, path in group:
                    old = conn.execute("SELECT original, mixed FROM mixes WHERE path=?",
                                       (str(path.relative_to(root)),)).fetchone()
                    pending.append((number, path, old))
                while pending:
                    jobs = []
                    for number, path, old in pending:
                        bed = next(choices)
                        tmp = path.with_name(f".mix-{uuid4().hex}.tmp")
                        jobs.append((number, path, bed, tmp, old))
                    try:
                        count, bad = apply_batch(conn, root, jobs, pool)
                    finally:
                        for job in jobs:
                            job[3].unlink(missing_ok=True)
                    mixed += count
                    skipped += len(jobs) - count - len(bad)
                    pending = []
                    for number, path, bed, _, old in jobs:
                        if number in bad:
                            if bed not in invalid:
                                invalid.add(bed)
                                print(f"[更换背景] {bed}，{bad[number]}", flush=True)
                            pending.append((number, path, old))
                if mixed + skipped >= next_log or mixed + skipped == len(files):
                    print(f"[进度] {mixed+skipped:,}/{len(files):,}，本次混音 {mixed:,}，"
                          f"已完成跳过 {skipped:,}，无效背景 {len(invalid):,}", flush=True)
                    next_log += 1000
    return mixed, skipped, len(invalid)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio_dir", type=Path, help="将原地覆盖的主音频目录")
    parser.add_argument("background_dir", type=Path, help="只读的静音或环境底噪目录")
    parser.add_argument("--workers", type=int, default=WORKERS, help="进程数，默认 32")
    args = parser.parse_args()
    try:
        run(args.audio_dir, args.background_dir, args.workers)
    except (ValueError, OSError, RuntimeError, ImportError, sqlite3.Error) as exc:
        parser.exit(1, f"[错误] {exc}\n已替换的文件可通过原命令续跑，保留 {JOURNAL}。\n")


if __name__ == "__main__":
    main()
