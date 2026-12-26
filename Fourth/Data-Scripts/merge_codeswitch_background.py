#!/usr/bin/env python3
"""将 shorten 结果原位合回全量时间戳，给非排除目录的多语录音混入连续背景音。

python3 -u Fourth/Data-Scripts/merge_codeswitch_background.py \
    背景目录1 背景目录2 timestamped.jsonl 筛选结果.shortened.jsonl 音频输出目录 排除目录

输出在全量清单旁边的 timestamped.background.jsonl。需要 numpy、soundfile。
背景音采样率与原音频不同时还需要 scipy。无需重新筛选或提供原来的中间清单。
无效背景音自动换用其他 WAV，路径和原因实时写入 timestamped.background.issues.jsonl。
中断后保留原背景音目录、参数和已完成的 WAV，直接重跑原命令即可。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from typing import NamedTuple

from filter_codeswitch_gaps import switch_intervals
from filter_multilingual import recording_languages


WORKERS = 32
SEED = 20261221
SNR_DB = 22                 # 背景 RMS 比录音中较响的语音帧低 22 dB
MAX_BG_DBFS = -36           # 控制不同背景文件混入后的最大 RMS
MAX_BG_PEAK = 0.06          # 防止短促的背景声过响
EXCLUDE_DIR = Path("/data/data_process/yb/multilingual_asr/data/TTS-codeswitch")
HEADER = re.compile(r"\[\d+(?:\.\d+)?ms\](?=<(?:spk\d+|[a-z]{2,3}(?:-[A-Za-z0-9]+)*)>)")


class Entry(NamedTuple):
    line: int
    offset: int
    path: str
    key: bytes
    last_ms: float
    long_gap: bool


def identity(row, gaps):
    """去掉可变的跨语种空隙，核对正文、标注结构、发音时长以及来源。

    shorten 改写了文件名和绝对毫秒数。把每个切换间隔压到零后，原行和新行
    的坐标相同。不能把新文件名中的筛选行号当作全量清单行号。
    """
    def relative(t):
        return round(float(t) - sum(max(0, min(t, b) - a) for a, b in gaps), 4)

    stamps = row.get("timestamps") or []
    # shorten 允许最后一段标注超过实际波形末尾最多 0.5 ms，并会将其截到末尾。
    # 末端单独校验，避免给其他时间戳也放宽精度。
    last = max((s["end_ms"] for s in stamps if isinstance(s, dict)
                and type(s.get("end_ms")) in (int, float)), default=0)

    def coordinate(k, v):
        if k in ("start_ms", "end_ms") and type(v) in (float, int):
            return "audio_tail" if k == "end_ms" and v == last else relative(v)
        return canonical(v)

    def canonical(value):
        if isinstance(value, list):
            return [canonical(v) for v in value]
        if isinstance(value, dict):
            return {k: coordinate(k, v) for k, v in value.items() if k != "duration_ms"}
        return value

    texts = [HEADER.sub("", m["content"]) for m in row.get("messages") or []
             if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str)]
    synthesis = row.get("synthesis") or row.get("original_synthesis") or {}
    clips = synthesis.get("clips") if isinstance(synthesis, dict) else None
    sources = sorted({clip["audio"] for clip in clips or []
                      if isinstance(clip, dict) and isinstance(clip.get("audio"), str)})
    # 一些旧数据只在 output.segments 中保存正文。
    output = row.get("output")
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            pass
    data = [row.get("id"), row.get("sample_id"), texts, canonical(stamps), canonical(output), sources]
    key = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).digest()
    return key, relative(last)


def scan_block(root, offset, start, lines, shortened):
    entries = []
    count = 0
    for number, raw in enumerate(lines, start):
        pos = offset
        offset += len(raw)
        if number == 1:
            raw = raw.removeprefix(b"\xef\xbb\xbf")
        if not raw.strip():
            continue
        count += 1
        try:
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError("需要 JSON 对象")
            if len(recording_languages(row)) < 2:
                if shortened:
                    raise ValueError("shorten 输入中存在非多语记录，请核对两个清单")
                continue
            paths = row.get("audios")
            if not (isinstance(paths, list) and len(paths) == 1 and isinstance(paths[0], str) and paths[0].strip()):
                raise ValueError("多语记录必须包含一个音频路径")
            path = os.path.abspath(os.path.join(root, paths[0]))
            gaps, _ = switch_intervals(row)
            key, last_ms = identity(row, gaps)
            entries.append(Entry(number, pos, path, key, last_ms, any(b - a > 2000 for a, b in gaps)))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{'shorten' if shortened else '全量'}清单第 {number} 行，{exc}") from exc
    return count, entries


def ordered(pool, func, jobs, workers):
    if pool is None:
        for args in jobs:
            yield func(*args)
        return
    pending = deque()
    for args in jobs:
        pending.append(pool.submit(func, *args))
        if len(pending) >= 2 * workers:
            yield pending.popleft().result()
    for job in pending:
        yield job.result()


def scan(path, shortened, pool, workers, audio_root):
    def blocks():
        with path.open("rb") as stream:
            first = 1
            while True:
                offset = stream.tell()
                lines = stream.readlines(1024 * 1024)
                if not lines:
                    return
                yield str(audio_root), offset, first, lines, shortened
                first += len(lines)

    entries = []
    count = 0
    for size, found in ordered(pool, scan_block, blocks(), workers):
        count += size
        entries.extend(found)
        if count // 50000 != (count-size) // 50000:
            print(f"[扫描] {path.name} {count:,} 条，多语 {len(entries):,}", flush=True)
    print(f"[清单] {path} 共 {count:,} 条，多语 {len(entries):,}", flush=True)
    return count, entries


def match_rows(originals, updates):
    """一条新记录只占用一条原记录。整份清单核对通过后才允许开始混音。"""
    def shortened_from(old, new):
        return (old.long_gap and not new.long_gap and old.key == new.key
                and 0 <= old.last_ms - new.last_ms <= 0.5)

    index = defaultdict(list)
    for item in originals:
        index[item.key].append(item)
    matches = {}
    # 优先锁定音频路径未变的记录，再匹配已重命名的 WAV。
    renamed = []
    seen = {}
    for new in updates:
        prior = seen.setdefault((new.path, new.key), new.line)
        if prior != new.line:
            raise ValueError(f"shorten 第 {prior} 和第 {new.line} 行重复，未合并")
        group = index.get(new.key, [])
        same = [old for old in group if old.path == new.path and old.last_ms == new.last_ms]
        if len(same) == 1:
            matches[same[0].line] = new
            group.remove(same[0])
        else:
            renamed.append(new)
    # 用完整筛选链保序的性质消解同文同时间的录音。仅当全部长间隔都能
    # 逐一对应，且新 WAV 编号与筛选文件的行号相符时，才能用这个顺序。
    pending = [old for old in originals if old.long_gap and old.line not in matches]
    if len(pending) == len(renamed) and all(
        shortened_from(old, new) and new.path.endswith(f".shortened_{new.line:09d}.wav")
        for old, new in zip(pending, renamed)
    ):
        matches.update((old.line, new) for old, new in zip(pending, renamed))
        return matches
    for new in renamed:
        group = index.get(new.key, [])
        candidates = [old for old in group if shortened_from(old, new)]
        if len(candidates) != 1:
            lines = [v.line for v in candidates[:5]]
            raise ValueError(f"shorten 第 {new.line} 行无法唯一匹配，候选原行 {lines}。"
                             "请检查原始清单版本、重复行及 shorten 来源")
        old = candidates[0]
        group.remove(old)
        matches[old.line] = new
    return matches


def backgrounds(*roots):
    paths = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"找不到背景音目录 {root}")
        files = {p.resolve() for p in root.rglob("*") if p.suffix.lower() == ".wav" and p.is_file()}
        print(f"[背景音] {root} 共 {len(files):,} 个 WAV", flush=True)
        paths.update(files)
    if not paths:
        raise ValueError("两个目录中都没有 WAV")
    return sorted(paths)


def assignments(files, n):
    """每轮先洗牌再无放回分配。背景更多时均分为 n 组，每组混成一条连续底音。"""
    rng = random.Random(SEED)
    order = list(files)
    if n < len(order):
        rng.shuffle(order)
        for i in range(n):
            yield order[i::n]
        return
    for i in range(n):
        j = i % len(order)
        if not j:
            rng.shuffle(order)
        yield [order[j]]


def rms(x):
    import numpy as np

    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def noise_track(path, frames, rate, rng):
    """从长背景随机取一段，短背景循环时只在首尾做平滑过渡。"""
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(str(path)) as src:
        if not len(src):
            raise ValueError("背景音为空")
        sr = src.samplerate
        need = math.ceil(frames * sr / rate)

        def read_mono():
            data = src.read(need, dtype="float32", always_2d=True)
            if not len(data):
                raise ValueError("背景音提前结束，无法继续读取")
            return data.mean(axis=1)

        start = rng.randint(0, max(len(src) - need, 0))
        src.seek(start)
        track = read_mono()
        if not np.any(track) and len(src) > need:
            # 随机切片可能落在长静音区。顺序找一段有声的背景，不能虚报已使用。
            src.seek(0)
            while src.tell() < len(src):
                track = read_mono()
                if np.any(track):
                    break
    if sr != rate:
        from scipy.signal import resample_poly
        factor = math.gcd(rate, sr)
        track = resample_poly(track, rate // factor, sr // factor)
    if len(track) < frames:
        fade = min(round(rate * 0.01), len(track) // 4)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            seam = track[-fade:] * (1 - ramp) + track[:fade] * ramp
            track = np.concatenate([track[fade:-fade], seam])
        track = np.roll(track, rng.randrange(len(track)))
        track = np.tile(track, math.ceil(frames / len(track)))
    track = track[:frames]
    level = rms(track)
    if not math.isfinite(level) or level <= 0:
        raise ValueError("背景音无有效信号")
    return track / level


def add_background(audio, rate, noise, level):
    """按统一配方原地混音，所有声道保持相同的相对增益。"""
    import numpy as np

    # 50 ms 帧的第 90 百分位避免长停顿显著拉低参考音量。全程只用一个增益。
    size = min(len(audio), max(1, round(rate * 0.05)))
    blocks = audio[:len(audio) // size * size].reshape(-1, size, audio.shape[1])
    levels = np.sqrt(np.mean(blocks * blocks, axis=(1, 2), dtype=np.float64))
    reference = max(float(np.percentile(levels, 90)), rms(audio), 0.002)
    target_rms = min(reference * 10 ** (-SNR_DB / 20), 10 ** (MAX_BG_DBFS / 20))
    noise *= min(target_rms / level, MAX_BG_PEAK / float(np.max(np.abs(noise))))
    audio += noise[:, None]
    peak = float(np.max(np.abs(audio)))
    if peak > 0.999:
        audio *= 0.999 / peak


def version(path):
    info = os.stat(path)
    return str(path), info.st_size, info.st_mtime_ns


class BadBeds(NamedTuple):
    number: int
    path: str
    beds: list
    errors: dict


def mix_one(number, path, beds, target):
    import numpy as np
    import soundfile as sf

    try:
        # 仅将背景文件的错误交给主进程换音。语音读取、依赖或写盘失败仍须报错。
        errors = {}
        versions = []
        for bed in beds:
            try:
                versions.append(version(bed))
            except OSError as exc:
                errors[bed] = str(exc)
        if errors:
            return BadBeds(number, path, beds, errors)
        # 保留旧版的配方、散列和文件名，使用实际参与混音的背景计算断点。
        recipe = ("mix-v1", SEED, SNR_DB, MAX_BG_DBFS, MAX_BG_PEAK, version(path),
                  versions)
        key = hashlib.sha256(repr(recipe).encode()).hexdigest()[:20]
        dest = target / f"{(number-1)//1000:05d}" / f"{number:09d}_{key}.wav"
        if dest.is_file():
            original, cached = sf.info(path), sf.info(str(dest))
            if (original.frames, original.samplerate, original.channels) == (
                    cached.frames, cached.samplerate, cached.channels):
                return number, str(dest), True, beds
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError("原音频为空或含非有限数值")
        rng = random.Random(SEED + number)
        noise = np.zeros(len(audio), np.float32)
        for bed in beds:
            try:
                track = noise_track(bed, len(audio), rate, rng)
            except (OSError, RuntimeError, ValueError) as exc:
                errors[bed] = str(exc)
                continue
            noise += track
        if errors:
            return BadBeds(number, path, beds, errors)
        level = rms(noise)
        if not level and len(beds) > 1:
            # 多段背景恰好反相抵消时，降低最后一段的权重后重新计算。
            noise -= 0.5 * track
            level = rms(noise)
        add_background(audio, rate, noise, level)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            sf.write(str(tmp_path), audio, rate, format="WAV", subtype="PCM_16")
            tmp_path.replace(dest)
        finally:
            tmp_path.unlink(missing_ok=True)
        return number, str(dest), False, beds
    except (RuntimeError, OSError, ValueError, ImportError) as exc:
        raise ValueError(f"原清单第 {number} 行混音失败 {path}，{exc}") from exc


def replace_beds(number, beds, files, invalid):
    """不改变原始洗牌序列。仅在本行遇到坏文件时随机选取其他背景，候选最多遍历一圈。"""
    if not invalid or not any(b in invalid for b in beds):
        return beds
    kept = [b for b in beds if b not in invalid]
    used = set(kept)
    start = random.Random(SEED + number).randrange(len(files))
    for offset in range(len(files)):
        bed = files[(start + offset) % len(files)]
        if bed not in invalid and bed not in used:
            kept.append(bed)
            used.add(bed)
            if len(kept) == len(beds):
                break
    return kept


def mix_recordings(eligible, files, target, pool, workers, issues):
    """主进程统一登记不可用 WAV，失败的录音优先重新入队，其他工作进程照常运行。"""
    invalid = set()
    usage = Counter()
    mixed = {}
    reused = 0
    retries = deque()
    planned = zip(eligible, assignments(files, len(eligible)))

    def jobs():
        while True:
            if retries:
                number, path, beds = retries.popleft()
            else:
                item = next(planned, None)
                if item is None:
                    return
                (number, path), beds = item
            yield number, path, replace_beds(number, beds, files, invalid), target

    with issues.open("w", encoding="utf-8", buffering=1) as log:
        # 最后一批任务返回时 jobs 可能已耗尽，此时继续处理队尾的重试。
        while True:
            for result in ordered(pool, mix_one, jobs(), workers):
                if isinstance(result, BadBeds):
                    for bed, reason in result.errors.items():
                        if bed in invalid:
                            continue
                        invalid.add(bed)
                        record = dict(line=result.number, source=result.path, background=str(bed), reason=reason)
                        log.write(json.dumps(record, ensure_ascii=False) + "\n")
                        if len(invalid) <= 5 or len(invalid) % 100 == 0:
                            print(f"[背景异常] 原清单第 {result.number} 行，{bed}，{reason}。"
                                  f"累计排除 {len(invalid):,} 个，详情见 {issues}", flush=True)
                    if len(invalid) == len(files):
                        raise ValueError(f"没有可用的背景音，未发布结果，详情见 {issues}")
                    retries.append((result.number, result.path, result.beds))
                    continue
                number, path, reused_file, beds = result
                usage.update(beds)
                mixed[number] = path
                reused += reused_file
                if len(mixed) % 1000 == 0:
                    print(f"[混音] {len(mixed):,}/{len(eligible):,} 条，断点复用 {reused:,} 条，"
                          f"无效背景音 {len(invalid):,} 个", flush=True)
            if not retries:
                break
    if not eligible:
        print("[注意] 没有可增强的多语录音，仅合并清单，背景音未使用。")
    elif len(mixed) != len(eligible) or any(b not in usage and b not in invalid for b in files):
        raise ValueError("背景音分配或录音增强不完整，未发布结果")
    else:
        print(f"[覆盖] 共 {len(files):,} 个背景音，实际使用 {len(usage):,} 个，"
              f"无效 {len(invalid):,} 个，每个使用 {min(usage.values())}～{max(usage.values())} 次", flush=True)
    return mixed, reused


def publish(original, shortened, output, matches, mixed, total, versions):
    """按原行写入，未替换的单语及排除行无需重新序列化。"""
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        count = replacements = augmented = 0
        with original.open("rb") as base, shortened.open("rb") as updates, staged.open("wb") as writer:
            for number, raw in enumerate(base, 1):
                if number == 1:
                    raw = raw.removeprefix(b"\xef\xbb\xbf")
                if not raw.strip():
                    continue
                new = matches.get(number)
                if new:
                    updates.seek(new.offset)
                    raw = updates.readline().removeprefix(b"\xef\xbb\xbf")
                    replacements += 1
                if number in mixed:
                    row = json.loads(raw)
                    row["audios"] = [mixed[number]]
                    augmented += 1
                    raw = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
                writer.write(raw.rstrip(b"\r\n") + b"\n")
                count += 1
                if count % 250000 == 0:
                    print(f"[写入] {count:,}/{total:,} 行", flush=True)
        if (count, replacements, augmented) != (total, len(matches), len(mixed)):
            raise ValueError("输出条数、替换条数或混音条数不一致，未发布结果")
        if versions != (version(original), version(shortened)):
            raise ValueError("运行期间输入清单发生变化，未发布结果")
        staged.rename(output)
    finally:
        staged.unlink(missing_ok=True)


def run(bg1, bg2, original, shortened, audio_dir, exclude_dir=EXCLUDE_DIR, workers=WORKERS):
    original, shortened = Path(original).absolute(), Path(shortened).absolute()
    output = original.with_suffix(".background.jsonl")
    issues = output.with_suffix(".issues.jsonl")
    if output.exists():
        raise FileExistsError(f"结果已存在，未覆盖 {output}")
    if original.samefile(shortened):
        raise ValueError("全量清单和 shorten 清单不能相同")
    if issues.is_symlink() or (issues.exists() and (issues.samefile(original) or issues.samefile(shortened))):
        raise ValueError(f"问题日志路径与输入冲突或指向其他文件，未覆盖 {issues}")
    versions = version(original), version(shortened)
    target = Path(audio_dir).resolve() / output.stem
    roots = [Path(bg1).resolve(), Path(bg2).resolve()]
    if any(target.is_relative_to(root) for root in roots):
        raise ValueError("请将音频输出目录放在背景音目录之外，避免重复读取生成的 WAV")
    files = backgrounds(*roots)
    exclude = Path(exclude_dir).absolute()
    real_exclude = exclude.resolve()

    def excluded(path):
        return Path(path).is_relative_to(exclude) or Path(path).resolve().is_relative_to(real_exclude)

    print(f"[开始] {workers} 进程，去重后 {len(files):,} 个背景音，排除 {exclude}", flush=True)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        # shorten 为新音频写绝对路径。原样保留行的相对路径沿用全量清单的目录。
        _, updates = scan(shortened, True, pool, workers, original.parent)
        total, originals = scan(original, False, pool, workers, original.parent)
        matches = match_rows(originals, updates)
        eligible = []
        for old in originals:
            current = matches.get(old.line, old)
            # 缩短后 WAV 可能已移出 TTS-codeswitch，仍须检查原来的路径。
            if excluded(old.path) or (current.path != old.path and excluded(current.path)):
                continue
            eligible.append((old.line, current.path))
        print(f"[合并] 原位匹配 {len(matches):,} 条，多语 {len(originals):,} 条，"
              f"排除 {len(originals)-len(eligible):,} 条，待混音 {len(eligible):,} 条", flush=True)
        del originals, updates
        mixed, reused = mix_recordings(eligible, files, target, pool, workers, issues)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    publish(original, shortened, output, matches, mixed, total, versions)
    print(f"[完成] 共 {total:,} 条，原位匹配 {len(matches):,} 条，增强 {len(mixed):,} 条，复用 {reused:,} 条")
    print(f"[输出] {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("background_1", type=Path, help="第一个背景音目录")
    parser.add_argument("background_2", type=Path, help="第二个背景音目录")
    parser.add_argument("original", type=Path, help="原始完整时间戳 JSONL")
    parser.add_argument("shortened", type=Path, help="缩短后的多语时间戳 JSONL")
    parser.add_argument("audio_dir", type=Path, help="增强音频输出目录")
    parser.add_argument("exclude_dir", nargs="?", type=Path, default=EXCLUDE_DIR,
                        help=f"不做混音的目录，默认 {EXCLUDE_DIR}")
    args = parser.parse_args()
    try:
        run(args.background_1, args.background_2, args.original, args.shortened,
            args.audio_dir, args.exclude_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
