#!/usr/bin/env python3
"""将 acoustic_ 音频配回已有 Fourth 流式训练行，输出原训练集及加噪副本。"""
from __future__ import annotations

from array import array
from codecs import BOM_UTF8
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import decode_chunk_ref, encode_chunk_ref
from fourth_asr.protocol import PROTOCOLS


# 直接修改这三个路径，然后运行 python Data-Scripts/augment_noisy_sft.py。
INPUT_JSONL = Path("/data/yb/Code/OmniCommit/datasets/fourth_source_1s_new/train.1000ms.jsonl")
NOISY_AUDIO_DIR = Path("/data/yb/Code/OmniCommit/datasets/acoustic_audios")
OUTPUT_JSONL = Path("/data/yb/Code/OmniCommit/datasets/fourth_source_1s_new/train.with_acoustic.1000ms.jsonl")

PREFIX = "acoustic_"
PROMPT_TOKENS = {p.system_prompt(mode): p.tokens for p in PROTOCOLS.values()
                 for mode in ("normalized", "verbatim")}


def row_source(row):
    meta = row.get("recast")
    if isinstance(meta, dict) and isinstance(meta.get("source_audio"), str) and meta["source_audio"]:
        return meta["source_audio"]
    return decode_chunk_ref(row["audios"][0])["path"]


def noisy_files(root, stats):
    files = defaultdict(list)

    def scan_error(exc):
        note_skip(stats, "无法读取的目录", exc)

    for parent, dirs, names in os.walk(root, onerror=scan_error):
        dirs.sort()
        for name in sorted(names):
            if name.startswith(PREFIX) and len(name) > len(PREFIX):
                files[name[len(PREFIX):]].append(Path(parent) / name)
    return files


def match_origin(origins, relative_directory):
    """重名时取目录后缀匹配最长的唯一原路径。没有目录依据或打平都跳过。"""
    if len(origins) == 1:
        return next(iter(origins))
    parents = {src: PurePosixPath(src.replace("\\", "/")).parent.parts for src in origins}
    for depth, part in enumerate(reversed(relative_directory.parts), 1):
        parents = {src: parts for src, parts in parents.items() if len(parts) >= depth and parts[-depth] == part}
        if len(parents) == 1:
            return next(iter(parents))
        if not parents:
            break
    return None


@lru_cache(maxsize=1024)
def audio_header(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    info = sf.info(str(path))
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"音频头无有效时长: {path}")
    return info.frames, info.samplerate


def source_intervals(row, source):
    refs = [decode_chunk_ref(value) for value in row["audios"]]
    previous_end = 0.
    for ref in refs:
        if ref["path"] != source or abs(ref["start"] - previous_end) > 1e-9:
            raise ValueError("原行的音频块来自不同文件或不连续")
        previous_end = ref["end"]
    if not refs:
        raise ValueError("原行没有音频块")
    meta = row.get("recast", {})
    if not isinstance(meta, dict):
        raise ValueError("原行 recast 不是对象")
    open_end = any(e["kind"] == "annotation_end" for e in meta.get("events", []))
    if not open_end:
        return refs, open_end, previous_end

    # 开放尾部的最后一个 end 是监督截止点。新版帧数足以还原原 WAV 全长。
    if "source_frames" in meta or "supervised_frames" in meta:
        total, used = meta.get("source_frames"), meta.get("supervised_frames")
        if type(total) is not int or type(used) is not int or not 0 < used <= total:
            raise ValueError("原行开放尾部的帧数无效")
        rate = round(used / previous_end)
        if rate <= 0 or abs(previous_end * rate - used) > 1e-5:
            raise ValueError("原行结束时间与 supervised_frames 不一致")
        return refs, open_end, total / rate
    # 旧版可能没有帧数。能读原 WAV 就核对全长，否则只验证实际受监督的区间。
    clean_path = Path(source)
    if clean_path.is_file():
        frames, rate = audio_header(clean_path)
        return refs, open_end, frames / rate
    return refs, open_end, None


def noisy_row(row, refs, open_end, full_seconds, path):
    frames, rate = audio_header(path)
    if full_seconds is not None and abs(full_seconds * rate - frames) > 1.00001:
        raise ValueError(f"时长不匹配，原音频 {full_seconds:.6f}s，加噪音频 {frames / rate:.6f}s")
    # 加噪可能伴随重采样。所有边界落在新文件的采样点上，最后一块仍遵循原监督范围。
    encoded = []
    start = 0
    for i, ref in enumerate(refs):
        end = round(ref["end"] * rate)
        if i == len(refs) - 1:
            if not open_end:
                end = frames
            elif full_seconds is not None and end > frames and ref["end"] * rate - frames <= 1.00001:
                end = frames  # 原监督直到物理文件末尾，重采样后的 WAV 可能少一个采样点。
        if not start < end <= frames:
            raise ValueError(f"第 {i + 1} 个音频区间在新文件上为空或越界")
        left, right = start / rate, end / rate
        padded = ref["input_seconds"]
        if (left, right) != (ref["start"], ref["end"]):
            padded = max(padded, (end - start) / rate)
        encoded.append(encode_chunk_ref(str(path), left, right, padded))
        start = end
    augmented = dict(row, audios=encoded)
    if "recast" in row:
        meta = dict(row["recast"], source_audio=str(path))
        if open_end or "source_frames" in meta or "supervised_frames" in meta:
            meta.update(source_frames=frames, supervised_frames=start)
        augmented["recast"] = meta
    return augmented


def note_skip(stats, reason, item):
    stats[reason] += 1
    if stats[reason] <= 5:
        print(f"[跳过增强] {reason}: {item}", flush=True)


def training_key(row):
    """同一加噪文件也可能配有不同监督，只有音频轮次和所有消息都一致才算已有。"""
    pair = [row["audios"], row["messages"]]
    return hashlib.sha256(json.dumps(pair, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).digest()


def copy_originals(source, staged, files, stats):
    source_tokens = Path(str(source) + ".tokens.txt")
    tokens = source_tokens.read_bytes() if source_tokens.is_file() else None
    origins = defaultdict(set)
    existing = defaultdict(Counter)
    offsets = array("Q")  # 仅记录候选行的字节位置，正文不常驻内存。
    with source.open("rb") as reader, staged.open("wb") as writer:
        for line_number, raw in enumerate(reader, 1):
            offset = writer.tell()
            writer.write(raw)
            if not raw.endswith(b"\n"):
                writer.write(b"\n")
            if line_number == 1:
                raw = raw.removeprefix(BOM_UTF8)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"输入第 {line_number} 行不是有效 JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"输入第 {line_number} 行需要一个 JSON 对象")
            stats["原训练行"] += 1
            if stats["原训练行"] % 50000 == 0:
                print(f"[原训练集] 已读 {stats['原训练行']} 行，候选 {len(offsets)} 行", flush=True)
            if tokens is None:
                try:
                    inventory = PROMPT_TOKENS[row["messages"][0]["content"]]
                except (IndexError, KeyError, TypeError):
                    pass
                else:
                    tokens = ("\n".join(inventory) + "\n").encode()
            try:
                src = row_source(row)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                note_skip(stats, "原行保留但无法匹配", f"行 {line_number}: {exc}")
                continue
            name = src.replace("\\", "/").rsplit("/", 1)[-1]
            if name in files:
                origins[name].add(src)
                offsets.append(offset)
            if name.startswith(PREFIX) and Path(src) in files.get(name[len(PREFIX):], ()):
                existing[Path(src)][training_key(row)] += 1
    if not stats["原训练行"]:
        raise ValueError("输入训练集没有记录")
    return origins, existing, offsets, tokens


def assign_files(root, files, origins, stats):
    matches = defaultdict(list)
    for name, candidates in files.items():
        if name not in origins:
            stats["未匹配文件"] += len(candidates)
            continue
        for candidate in candidates:
            src = match_origin(origins[name], candidate.parent.relative_to(root))
            if src is None:
                note_skip(stats, "原音频重名无法区分", candidate)
            else:
                matches[src].append(candidate)
    return matches


def append_variants(staged, offsets, matches, existing, stats):
    # 从已写好的原行读取快照，按原顺序追加。只回读与加噪文件同名的候选行。
    with staged.open("rb") as reader, staged.open("ab") as writer:
        for i, offset in enumerate(offsets, 1):
            if i % 10000 == 0:
                print(f"[增强] 已处理候选 {i}/{len(offsets)}，已追加 {stats['新增训练行']} 行", flush=True)
            reader.seek(offset)
            row = json.loads(reader.readline())
            src = row_source(row)
            if src not in matches:
                continue
            try:
                refs, open_end, full_seconds = source_intervals(row, src)
            except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as exc:
                note_skip(stats, "原行音频区间异常", f"{src}: {exc}")
                continue
            for candidate in matches[src]:
                try:
                    variant = noisy_row(row, refs, open_end, full_seconds, candidate)
                except (ValueError, OSError, RuntimeError) as exc:
                    note_skip(stats, "音频不可用或时长不符", f"{candidate}: {exc}")
                    continue
                if candidate in existing:
                    key = training_key(variant)
                    if existing[candidate][key]:
                        existing[candidate][key] -= 1
                        stats["输入已有的相同增强行"] += 1
                        continue
                writer.write(json.dumps(variant, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
                stats["新增训练行"] += 1
                if full_seconds is None:
                    stats["旧行仅核对监督区间"] += 1


def augment(input_jsonl, noisy_dir, output_jsonl):
    source, root, output = (Path(p).resolve() for p in (input_jsonl, noisy_dir, output_jsonl))
    if source == output or (output.exists() and output.samefile(source)):
        raise ValueError("输出 JSONL 不能是输入训练集")
    if not root.is_dir():
        raise NotADirectoryError(root)
    stats = Counter(dict.fromkeys(("原训练行", "新增训练行", "未匹配文件", "原音频重名无法区分", "音频不可用或时长不符"), 0))
    files = noisy_files(root, stats)
    stats["带前缀文件"] = sum(map(len, files.values()))
    print(f"[扫描] {root} 下发现 {stats['带前缀文件']} 个带 {PREFIX} 前缀的文件", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    audio_header.cache_clear()
    with TemporaryDirectory(prefix=".acoustic-sft-", dir=output.parent) as tmp:
        staged = Path(tmp) / "combined.jsonl"
        origins, existing, offsets, tokens = copy_originals(source, staged, files, stats)
        matches = assign_files(root, files, origins, stats)
        del origins, files
        append_variants(staged, offsets, matches, existing, stats)

        # 训练启动器按 JSONL 文件名读取 token 清单，先发布清单，再发布数据。
        if tokens is not None:
            companion = Path(str(output) + ".tokens.txt")
            pending = Path(tmp) / "tokens"
            pending.write_bytes(tokens)
            try:
                os.link(pending, companion)
            except FileExistsError:
                if companion.read_text(encoding="utf-8-sig").splitlines() != tokens.decode("utf-8-sig").splitlines():
                    raise ValueError(f"输出已有另一套动作 token，请更换输出文件名: {companion}")
        else:
            print("[提示] 输入没有 token 清单，也未识别出 Fourth 系统提示词。", flush=True)
        staged.replace(output)
    stats["输出总行数"] = stats["原训练行"] + stats["新增训练行"]
    print(f"[完成] {output}\n{json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


if __name__ == "__main__":
    augment(INPUT_JSONL, NOISY_AUDIO_DIR, OUTPUT_JSONL)
