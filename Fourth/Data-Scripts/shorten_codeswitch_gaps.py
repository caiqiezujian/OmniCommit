#!/usr/bin/env python3
"""仅压缩换语种时超过 2 秒的标注间隔。输入可以混合两类数据。

python3 -u Fourth/Data-Scripts/shorten_codeswitch_gaps.py input.jsonl /path/to/new_audio

输出 input.shortened.jsonl。未命中的行沿用原音频。保留的是间隔两端的原声，
其中可能有背景音。原始分轨不可用时改用成品音频，并在 issues.jsonl 中记录。
依赖 numpy、soundfile，原始音频需要重采样时还需要 scipy。
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from filter_codeswitch_gaps import switch_intervals
from filter_multilingual import has_source_pair


THRESHOLD_MS = 2000
WORKERS = 32
PRINT_EVERY = 1000


def read_donor(clip, root, rate):
    """先按原始采样率取指定区间，再按合成脚本的规则转成单声道、重采样。"""
    with sf.SoundFile(str(root / clip["audio"])) as src:
        sr = src.samplerate
        if sr != clip.get("source_rate", sr) or len(src) != clip.get("source_frames", len(src)):
            raise ValueError(f"原音频采样率或总帧数已变化 {src.name}")
        # 非整倍采样率下，裁一帧成品未必能对应整数个原始帧。重建时复用原裁剪
        # 区间和滤波相位，再从重采样结果中取成品帧，避免多轮重建出现偏差。
        render = clip.get("resample_crop", {})
        lo = render.get("source_start_frame", clip.get("source_start_frame", 0))
        hi = render.get("source_end_frame", clip.get("source_end_frame", len(src)))
        offset = render.get("offset_frames", 0)
        if not 0 <= lo < hi <= len(src):
            raise ValueError(f"原音频裁剪范围无效 {src.name}")
        length = clip["end_frame"] - clip["start_frame"]
        available = round((hi - lo) * rate / sr)
        if (not render and available != length) or not 0 <= offset < offset + length <= available:
            raise ValueError(f"原音频长度与拼接帧数不符 {src.name}")
        src.seek(lo)
        pcm = src.read(hi - lo, dtype="float32", always_2d=True)
        if len(pcm) != hi - lo:
            raise ValueError(f"原音频读取不完整 {src.name}")
        clip.update(source_rate=sr, source_frames=len(src))
        clip.setdefault("source_start_frame", lo)
        clip.setdefault("source_end_frame", hi)
    mono = pcm.mean(axis=1, dtype=np.float32)
    if sr != rate:
        from scipy.signal import resample_poly
        divisor = math.gcd(sr, rate)
        mono = resample_poly(mono, rate // divisor, sr // divisor)
    return mono[offset:offset + length]


def rebuild(synthesis, root):
    """按原拼接时间轴重建，保留各段真实首尾和原来未命中的短间隔。"""
    rate = synthesis["sample_rate"]
    clips = synthesis["clips"]
    pieces = []
    cursor = 0
    for clip in clips:
        start, end = clip["start_frame"], clip["end_frame"]
        if not cursor <= start < end:
            raise ValueError("合成音频片段越界或重叠")
        if start > cursor:
            pieces.append(np.zeros(start - cursor, dtype=np.float32))
        pieces.append(read_donor(clip, root, rate))
        cursor = end
    return np.concatenate(pieces), rate


def load_audio(row, root):
    reason = None
    if has_source_pair(row):
        synthesis = deepcopy(row["synthesis"])
        try:
            pcm, rate = rebuild(synthesis, root)
            row["synthesis"] = synthesis
            return pcm, rate, "rebuilt", None
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as exc:
            reason = f"无法从原音频重建，改用成品音频。{exc}"
    pcm, rate = sf.read(str(root / row["audios"][0]), dtype="float32")
    return pcm, rate, "fallback" if reason else "trimmed", reason


def retained_ranges(start, end, cuts):
    """把原时间轴上 [start, end) 中未删除的部分逐个返回，单位为采样帧。"""
    for lo, hi in cuts:
        if lo >= end:
            break
        if start < lo:
            yield start, lo
        start = max(start, hi)
    if start < end:
        yield start, end


def project(position, cuts):
    # 使用原始坐标累计每个删除区间的贡献，跨过裁剪点的父段首尾分别映射。
    return position - sum(max(0, min(position, hi) - lo) for lo, hi in cuts)


def retime_clips(synthesis, rate, frames, cuts):
    """同步原音频裁剪位置和新成品位置。source_offset 始终是原清单的字节偏移。"""
    clips = synthesis.get("clips")
    if not clips:
        return
    if synthesis.get("sample_rate", rate) != rate:
        raise ValueError("合成元数据与音频采样率不一致")
    result, cropped = [], set()
    cursor = 0
    for clip in clips:
        start, end = clip["start_frame"], clip["end_frame"]
        if not cursor <= start < end <= frames:
            raise ValueError("合成片段帧区间无效")
        cursor = end
        ranges = list(retained_ranges(start, end, cuts))
        if ranges != [(start, end)]:
            cropped.add(clip.get("audio"))
        for a, b in ranges:
            left, right = project(a, cuts), project(b, cuts)
            previous = result[-1]["end_frame"] if result else 0
            new = dict(clip, start_frame=left, end_frame=right,
                       gap_before_ms=(left - previous) * 1000 / rate)
            if (a, b) != (start, end) and "source_start_frame" in clip:
                lo = clip["source_start_frame"]
                sr = clip.get("source_rate", rate)
                if sr != rate:
                    render = dict(clip.get("resample_crop", {}))
                    render.setdefault("source_start_frame", lo)
                    render.setdefault("source_end_frame", clip["source_end_frame"])
                    render["offset_frames"] = render.get("offset_frames", 0) + a - start
                    new["resample_crop"] = render
                    lo = render["source_start_frame"]
                    start_offset = render["offset_frames"]
                else:
                    start_offset = a - start
                if a != start:
                    new["source_start_frame"] = lo + round(start_offset * sr / rate)
                if b != end:
                    new["source_end_frame"] = lo + round((start_offset + b - a) * sr / rate)
                if new["source_start_frame"] >= new["source_end_frame"]:
                    raise ValueError("裁剪后原音频区间为空")
            result.append(new)
    # 同一来源可能在 A→B→A 中多次出现，完整使用标记针对该来源的全部片段。
    for clip in result:
        if clip.get("audio") in cropped:
            if "source_usage" in clip:
                clip["source_usage"] = "partial"
            if "whole_source_used" in clip:
                clip["whole_source_used"] = False
    synthesis["clips"] = result
    if "languages" in synthesis and all("language" in clip for clip in result):
        route = [clip["language"] for clip in result]
        synthesis["languages"] = route
        if "language_switches" in synthesis:
            synthesis["language_switches"] = sum(a != b for a, b in zip(route, route[1:]))


def retime_annotations(row, rate, frames, cuts):
    ms_cuts = [(start * 1000 / rate, end * 1000 / rate) for start, end in cuts]
    old_duration = frames * 1000 / rate
    duration = project(frames, cuts) * 1000 / rate

    def shift(value):
        if type(value) not in (int, float) or not 0 <= value <= old_duration + 0.5:
            raise ValueError(f"时间戳 {value} ms 超出原音频长度 {old_duration} ms")
        return min(duration, project(value, ms_cuts))

    def visit(item):
        if isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for key in ("start_ms", "end_ms"):
                if key in item:
                    item[key] = shift(item[key])
            if "start_ms" in item and "end_ms" in item:
                if item["end_ms"] <= item["start_ms"]:
                    raise ValueError("裁剪会删除完整的已标注区间")
                if "duration_ms" in item:
                    item["duration_ms"] = item["end_ms"] - item["start_ms"]
            for child in item.values():
                if isinstance(child, (list, dict)):
                    visit(child)

    visit(row["timestamps"])  # 包括 spans、merge_source_units 和词级标注
    output = row.get("output")
    if isinstance(output, dict):
        visit(output)
    elif isinstance(output, str) and ('"start_ms"' in output or '"end_ms"' in output):
        annotation = json.loads(output)
        visit(annotation)
        row["output"] = json.dumps(annotation, ensure_ascii=False, separators=(",", ":"))
    for message in row.get("messages", []):
        if message.get("role") == "assistant" and isinstance(message.get("content"), str):
            message["content"] = re.sub(
                r"\[(\d+(?:\.\d+)?)ms\](?=<(?:spk\d+|[a-z]{2,3}(?:-[A-Za-z0-9]+)*)>)",
                lambda m: f"[{shift(float(m[1])):.12g}ms]", message["content"])
    for field, value in (("duration_ms", duration), ("duration_s", duration / 1000)):
        if field in row:
            row[field] = value


def shorten(row, root, intervals):
    pcm, rate, mode, warning = load_audio(row, root)
    if not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError("音频为空或含无效数值")
    # 同一条录音在不同进程数、不同输入顺序下得到相同的间隔。
    rng = random.Random(row["audios"][0])
    cuts = []
    for left, right in intervals:
        flank_ms = rng.randint(100, 200) if mode == "rebuilt" else 200
        lo = round((left + flank_ms) * rate / 1000)
        hi = round((right - flank_ms) * rate / 1000)
        if not 0 <= lo < hi <= len(pcm):
            raise ValueError(f"换语种间隔 [{left}, {right}] ms 超出音频范围")
        cuts.append((lo, hi))
    result = np.concatenate([pcm[a:b] for a, b in retained_ranges(0, len(pcm), cuts)])
    retime_annotations(row, rate, len(pcm), cuts)
    if row.get("synthesis"):
        try:
            retime_clips(row["synthesis"], rate, len(pcm), cuts)
        except (KeyError, ValueError, TypeError) as exc:
            if mode == "rebuilt" or "original_synthesis" in row:
                raise
            # 旧版可能只有来源地址，缺失帧范围。不能用旧成品的帧号标注新文件。
            row["original_synthesis"] = row.pop("synthesis")
            mode = "fallback"
            warning = f"{warning or ''} 原拼接信息已另存 original_synthesis。{exc}"
    after, _ = switch_intervals(row)
    if any(right - left > THRESHOLD_MS for left, right in after):
        raise ValueError("裁剪后仍存在超阈值换语种间隔")
    return result, rate, mode, warning


def encode(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def process(item, *, root, stage, target):
    number, raw = item
    if number == 1:
        raw = raw.removeprefix(b"\xef\xbb\xbf")
    if not raw.strip():
        return "blank", 0, b"", b""
    try:
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError("需要 JSON 对象")
    except ValueError as exc:
        raise ValueError(f"输入第 {number} 行解析失败，{exc}") from exc
    original = raw.rstrip(b"\r\n") + b"\n"
    paths = row.get("audios")

    def issue(reason, message):
        return encode(dict(line=number, audios=paths, reason=reason, detail=str(message)))

    intervals, incomplete = switch_intervals(row)
    long_gaps = [(a, b) for a, b in intervals if b - a > THRESHOLD_MS]
    if not long_gaps:
        if incomplete:
            return "uncertain", 0, original, issue("uncertain", "部分语种边界没有可靠时间，保留原行")
        return "unchanged", 0, original, b""
    try:
        if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str):
            raise ValueError("audios 应包含一个成品音频路径")
        pcm, rate, mode, warning = shorten(row, root, long_gaps)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, OverflowError) as exc:
        # 不丢行，不把处理失败的录音记为已修复。
        return "failed", 0, original, issue("failed", exc)
    relative = Path(f"{(number - 1) // 1000:05d}") / f"{target.name}_{number:09d}.wav"
    output = stage / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), pcm, rate, subtype="PCM_16")
    row["audios"] = [str(target / relative)]
    return mode, len(long_gaps), encode(row), issue(mode, warning) if warning else b""


def ordered_results(stream, job, workers):
    if workers == 1:
        yield from map(job, enumerate(stream, 1))
        return
    pending = deque()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in enumerate(stream, 1):
            pending.append(pool.submit(job, item))
            if len(pending) >= 4 * workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def run(source, audio_dir, workers=WORKERS):
    source, audio_dir = Path(source).absolute(), Path(audio_dir).resolve()
    result = source.with_suffix(".shortened.jsonl")
    issues = source.with_suffix(".shortened.issues.jsonl")
    target = audio_dir / result.stem
    for path in (result, issues, target):
        if path.exists():
            raise FileExistsError(f"输出已存在，未覆盖 {path}")
    audio_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    print(f"[开始] {source}，{workers} 进程，换语种间隔 > {THRESHOLD_MS} ms", flush=True)
    with TemporaryDirectory(dir=audio_dir, prefix=".wav-") as audio_tmp, \
            TemporaryDirectory(dir=source.parent, prefix=".jsonl-") as text_tmp:
        stage = Path(audio_tmp) / "audio"
        stage.mkdir()
        job = partial(process, root=source.parent, stage=stage, target=target)
        manifest, notes = Path(text_tmp) / result.name, Path(text_tmp) / issues.name
        with source.open("rb") as stream, manifest.open("wb") as writer, notes.open("wb") as log:
            for mode, hits, line, note in ordered_results(stream, job, workers):
                writer.write(line)
                log.write(note)
                counts[mode] += 1
                counts["cuts"] += hits
                counts["rows"] += bool(line)
                if note and counts[mode] <= 3:
                    print(f"[注意] {note.decode().strip()}", flush=True)
                if line and counts["rows"] % PRINT_EVERY == 0:
                    print(f"[进度] {counts['rows']:,} 条，重拼 {counts['rebuilt']:,}，"
                          f"裁剪 {counts['trimmed'] + counts['fallback']:,}，失败 {counts['failed']:,}", flush=True)
        published = []
        try:
            if counts["cuts"]:
                stage.rename(target)
                published.append((target, stage))
            if notes.stat().st_size:
                notes.rename(issues)
                published.append((issues, notes))
            manifest.rename(result)
        except OSError:
            for final, staged in reversed(published):
                final.rename(staged)
            raise
        if issues.exists():
            print(f"[需要核对] {issues}")
    print(f"[完成] {counts['rows']:,} 条，共压缩 {counts['cuts']:,} 处。重拼 {counts['rebuilt']:,}，"
          f"成品裁剪 {counts['trimmed']:,}，原音频不可用改裁成品 {counts['fallback']:,}，"
          f"未命中 {counts['unchanged']:,}，标注不全 {counts['uncertain']:,}，失败保留原行 {counts['failed']:,}")
    print(f"[输出] {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_jsonl", type=Path, help="筛选后的时间戳 JSONL")
    parser.add_argument("audio_dir", type=Path, help="存放新 WAV 的目录")
    args = parser.parse_args()
    try:
        run(args.input_jsonl, args.audio_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
