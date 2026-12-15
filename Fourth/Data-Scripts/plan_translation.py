#!/usr/bin/env python3
"""旧版多轮翻译规划。完整时间戳单轮干预请运行 translate_pipeline.py。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
import tempfile
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sample_switch_audit import index_timestamps, lookup, path_key, raw_line, records, timestamp_parts
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import EOS, SPK_CHANGE, WAIT, get_protocol
from fourth_asr.timestamped_source import HEADER_TIME, TAG


# 可直接修改这三个路径，或依次传入训练集、时间戳、输出目录。输出目录需为空或不存在。
TRAIN_JSONL = Path("/data/yb/Code/OmniCommit/datasets/fourth_source_1s_new/train.mixed_1s_2to5s.jsonl")
TIMESTAMP_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/timestamps_filter.jsonl")
OUTPUT_DIR = TRAIN_JSONL.parent / "translation_plan"
AUDIO_ROOT = None  # 时间戳中使用相对路径时，填原 recast 的 --audio-root。
SEED = 20261214
PERCENT = 15
PRINT_EVERY = 50000
LENGTH_WEIGHTS = {1: 50, 2: 30, 3: 20}  # 连续翻译几个 DIRECT，WAIT 不占名额。
TARGETS = {
    "zh": ("en", "ru", ("fr", "de", "ja")),
    "en": ("zh", "ru", ("fr", "de", "ja")),
}
OTHER_TARGETS = ("zh", "en", ("ja", "ko", "ru", "th", "ar", "es", "pt"))
PROTOCOL = get_protocol("speaker")
ALIASES = {"ara": "ar", "arb": "ar", "arabic": "ar", "阿拉伯语": "ar", "阿语": "ar",
           "tha": "th", "thai": "th", "泰语": "th", "zho": "zh", "cmn": "zh", "eng": "en",
           "jpn": "ja", "kor": "ko", "rus": "ru", "fra": "fr", "deu": "de", "spa": "es",
           "por": "pt", "ita": "it"}
EXCLUDED_TAG = re.compile(r"<(?:ar|ara|arb|th|tha)(?:[-_][a-z0-9]+)*>", re.I)


class Skip(ValueError):
    """一条无法可靠规划的数据。"""


def language(label):
    if not isinstance(label, str):
        return None
    code = label.strip().strip("<>").lower().replace("_", "-").split("-", 1)[0]
    code = ALIASES.get(code, code)
    if code in ("ar", "th"):
        raise Skip("contains_ar_or_th")
    if code not in ("unk", "und", "mul", "zxx") and re.fullmatch("[a-z]{2,3}", code):
        return code
    return None


def check_metadata(item):
    """任一标注层含 ar/th 就排除整条录音，包括没有被选作翻译的片段。"""
    scalar = language(item.get("language"))
    labels = item.get("languages", [])
    if isinstance(labels, str):
        labels = [labels]
    codes = {code for value in labels if (code := language(value))} if isinstance(labels, list) else set()
    for key in ("text", "source_text", "content", "content_original"):
        value = item.get(key)
        if isinstance(value, str) and EXCLUDED_TAG.search(value):
            raise Skip("contains_ar_or_th")
    children = item.get("spans") or []
    if not isinstance(children, list):
        raise Skip("invalid_span")
    nested = set()
    for child in children:
        if not isinstance(child, dict):
            raise Skip("invalid_span")
        nested.update(check_metadata(child))
    if (scalar and codes and scalar not in codes) or (codes and nested and codes != nested):
        raise Skip("language_conflict")
    if scalar and len(nested) == 1 and scalar not in nested:
        raise Skip("language_conflict")
    return codes or nested or ({scalar} if scalar else set())


def align_text(text):
    # 重铸时会去掉换行或补空格，导出时仍使用原始训练正文。
    return "".join(unicodedata.normalize("NFC", text).split())


def project_punctuation(text, track, training):
    """仅容许原句号被移除或换成中文逗号。整篇对齐，保护跨轮小数点。"""
    if text == training:
        return track
    result = []
    for i, char in enumerate(text):
        following = training[len(result):len(result) + 1]
        if char == following:
            result.append(track[i])
            continue
        decimal = i > 0 and text[i - 1].isdigit() and text[i + 1:i + 2].isdigit()
        if char not in ".。．" or decimal:
            raise Skip("text_mismatch")
        if following == "，":
            result.append(track[i])
    if len(result) != len(training):
        raise Skip("text_mismatch")
    return result


def read_marked(parts):
    """允许语种跨段继承，缺失的语种暂留空，随后用完整转写核对。"""
    text, track = [], []
    current = None
    for codes, piece in parts:
        if len(codes) == 1:
            current = next(iter(codes))
        piece = HEADER_TIME.sub("", piece)
        start = 0
        segment_codes = set()
        for tag in (*TAG.finditer(piece), None):
            body = align_text(piece[start:tag.start() if tag else None])
            if body:
                text.append(body)
                track.extend([current] * len(body))
                segment_codes.add(current)
            if tag:
                name = tag.group(1)
                if not re.fullmatch(r"spk[0-9]+", name):
                    current = language(name)
                    if not current:
                        raise Skip("invalid_language_tag")
                start = tag.end()
        if codes and segment_codes and codes != segment_codes:
            raise Skip("language_conflict")
    return "".join(text), track


def language_track(annotation):
    """按正文顺序对齐完整标注和时间戳。系统提示中的语种示例不参与判断。"""
    check_metadata(annotation)
    messages = annotation.get("messages") or []
    if not isinstance(messages, list):
        raise Skip("invalid_annotation_messages")
    output = annotation.get("output")
    if isinstance(output, str) and EXCLUDED_TAG.search(output):
        raise Skip("contains_ar_or_th")
    if isinstance(output, dict) and isinstance(output.get("segments"), list):
        for part in output["segments"]:
            if isinstance(part, dict):
                check_metadata(part)
    times, pieces = timestamp_parts(annotation)
    text, track = read_marked((check_metadata(t), p) for t, p in zip(times, pieces))
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        check_metadata(msg)
        content = msg.get("content")
        if not isinstance(content, str):
            raise Skip("invalid_annotation_messages")
        reference, codes = read_marked([(set(), content)])
        if text != reference:
            raise Skip("annotation_text_mismatch")
        for i, code in enumerate(codes):
            if code:
                if track[i] and track[i] != code:
                    raise Skip("language_conflict")
                track[i] = code
    if None in track:
        raise Skip("missing_language")
    return text, track


@dataclass(frozen=True)
class Reply:
    turn: int
    text: str
    language: str | None
    change: bool


def read_training(row):
    if not isinstance(row, dict) or not isinstance(row.get("audios"), list) or not row["audios"]:
        raise Skip("invalid_train_row")
    meta = row.get("recast", {})
    if not isinstance(meta, dict):
        raise Skip("invalid_recast")
    source = meta.get("source_audio")
    previous_end = 0.0
    for encoded in row["audios"]:
        ref = decode_chunk_ref(encoded)
        if source is None:
            source = ref["path"]
        if ref["path"] != source:
            raise Skip("source_audio_conflict")
        if abs(ref["start"] - previous_end) > 1e-8:
            raise Skip("discontinuous_audio")
        previous_end = ref["end"]
    messages = row.get("messages")
    end = 1 + 2 * len(row["audios"])
    if (not isinstance(messages, list) or len(messages) not in (end, end + 2)
            or not all(isinstance(m, dict) for m in messages) or messages[0].get("role") != "system"):
        raise Skip("invalid_messages")
    suffix = [(m.get("role"), m.get("content")) for m in messages[end:]]
    if suffix and suffix != [("user", EOS), ("assistant", WAIT)]:
        raise Skip("invalid_eof")
    replies = []
    for turn in range(1, len(row["audios"]) + 1):
        user, answer = messages[2 * turn - 1:2 * turn + 1]
        if (user.get("role"), user.get("content"), answer.get("role")) != ("user", "<audio>", "assistant"):
            raise Skip("invalid_messages")
        if answer.get("loss") is False:
            raise Skip("already_masked")
        body = PROTOCOL.parse_reply(answer.get("content"))
        if body:
            replies.append((turn, body))
    return source, replies


def align_replies(replies, annotation):
    text, track = language_track(annotation)
    bodies = [(turn, body, body.replace(SPK_CHANGE, "")) for turn, body in replies]
    keys = [align_text(plain) for _, _, plain in bodies]
    aligned = project_punctuation(text, track, "".join(keys))
    offset = 0
    result = []
    for (turn, body, plain), key in zip(bodies, keys):
        end = offset + len(key)
        codes = set(aligned[offset:end])
        offset = end
        # 一个 DIRECT 内部换人或混语时保留原轮，禁止跨过它去拼两侧的翻译。
        code = None
        if len(codes) == 1 and SPK_CHANGE not in body.removeprefix(SPK_CHANGE) and any(c.isalpha() for c in plain):
            code = codes.pop()
        result.append(Reply(turn, plain, code, body.startswith(SPK_CHANGE)))
    return result, sorted(set(track))


def target_language(source, rng):
    first, second, others = TARGETS.get(source, OTHER_TARGETS)
    draw = rng.randrange(100)
    if draw < 45:
        return first
    if draw < 90:
        return second
    return rng.choice([code for code in others if code != source])


def plan_window(replies, rng):
    """每条记录选一处，最后一轮保持原语监督。仅在可用长度之间按权重抽取。"""
    starts = {length: [] for length in LENGTH_WEIGHTS}
    for i, reply in enumerate(replies):
        if not reply.language:
            continue
        for length in LENGTH_WEIGHTS:
            if i + length >= len(replies) or replies[i + length].language != reply.language:
                break
            starts[length].append(i)
    lengths = [length for length, valid in starts.items() if valid]
    if not lengths:
        raise Skip("no_same_language_recovery")
    length = rng.choices(lengths, weights=[LENGTH_WEIGHTS[k] for k in lengths])[0]
    first = rng.choice(starts[length])
    history = replies[first:first + length]
    recovery = replies[first + length]
    return {
        "source_lang": recovery.language, "target_lang": target_language(recovery.language, rng),
        "translation_turns": [item.turn for item in history], "texts": [item.text for item in history],
        "speaker_change_turns": [item.turn for item in history if item.change],
        "recovery_turn": recovery.turn, "recovery_text": recovery.text,
    }


def dump_line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def scan(train, stamps, db, root, candidates, skipped_file, rng):
    skipped, by_language, by_kind = Counter(), Counter(), Counter()
    total = eligible = 0
    for line, offset, raw in records(train):
        total += 1
        if total % PRINT_EVERY == 0:
            print(f"[训练集] 已检查 {total:,} 条，可规划 {eligible:,} 条", flush=True)
        info = {"train_line": line}
        try:
            row = json.loads(raw)
            source, replies = read_training(row)
            info["source_audio"] = source
            if len(replies) < 2:
                raise Skip("too_few_directs")
            try:
                pos, stamp_line, method = lookup(db, path_key(source, root), acoustic=True)
            except ValueError as exc:
                reason = "ambiguous_timestamp" if "ambiguous" in str(exc) else "missing_timestamp"
                raise Skip(reason) from exc
            info.update(timestamp_line=stamp_line, match=method)
            stamps.seek(pos)
            aligned, languages = align_replies(replies, json.loads(stamps.readline()))
            window = plan_window(aligned, rng)
        except ValueError as exc:
            reason = str(exc) if isinstance(exc, Skip) else "invalid_record"
            skipped[reason] += 1
            dump_line(skipped_file, {**info, "reason": reason, "detail": str(exc.__cause__ or exc)})
            continue
        eligible += 1
        by_language.update(languages)
        by_kind["mono" if len(languages) == 1 else "multi"] += 1
        dump_line(candidates, [offset, {**info, "languages": languages, **window}])
    return {"train_rows": total, "eligible": eligible, "skipped": dict(skipped),
            "by_language": dict(by_language), "by_kind": dict(by_kind)}


def export(train, candidates, output, eligible, percent, seed):
    # 已知合格总数后再等概率不放回抽样。只需要回读入选的训练行。
    rng = random.Random(seed)
    remaining, needed = eligible, (eligible * percent + 50) // 100
    selected = tasks = 0
    directions, lengths, languages, kinds = Counter(), Counter(), Counter(), Counter()
    print(f"[抽样] 合格 {eligible:,} 条，计划抽取 {needed:,} 条", flush=True)
    candidates.seek(0)
    with (output / "sampled_train.jsonl").open("wb") as original, \
            (output / "plan.jsonl").open("w", encoding="utf-8", newline="\n") as plans:
        for raw in candidates:
            choose = rng.randrange(remaining) < needed
            remaining -= 1
            if not choose:
                continue
            needed -= 1
            offset, plan = json.loads(raw)
            train.seek(offset)
            raw_line(original, train.readline())
            selected += 1
            dump_line(plans, {"sample_id": selected, **plan})
            n = len(plan["texts"])
            tasks += n
            lengths[n] += 1
            languages.update(plan["languages"])
            kinds["mono" if len(plan["languages"]) == 1 else "multi"] += 1
            directions[plan["source_lang"] + "->" + plan["target_lang"]] += 1
            if selected % PRINT_EVERY == 0:
                print(f"[写入] {selected:,} 条，待翻译正文 {tasks:,} 段", flush=True)
    if remaining or needed:
        raise RuntimeError("候选清单条数发生变化")
    return {"selected": selected, "translation_texts": tasks, "directions": dict(directions),
            "translation_lengths": {str(k): v for k, v in lengths.items()},
            "sampled_by_language": dict(languages), "sampled_by_kind": dict(kinds)}


def fingerprint(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def run(train_jsonl, timestamp_jsonl, output_dir, *, seed=SEED, percent=PERCENT, audio_root=None):
    if not isinstance(percent, int) or not 1 <= percent <= 100:
        raise ValueError("percent 应为 1～100 的整数")
    train_path, stamp_path = (Path(p).resolve(strict=True) for p in (train_jsonl, timestamp_jsonl))
    out = Path(output_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"请指定新目录，避免覆盖已有结果 {out}")
    root = Path(audio_root).resolve() if audio_root else stamp_path.parent
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = (train_path, stamp_path)
    before = [fingerprint(p) for p in inputs]
    report = {"train_jsonl": str(train_path), "timestamp_jsonl": str(stamp_path),
              "audio_root": str(root), "seed": seed, "percent": percent}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        # 时间戳偏移索引和候选清单只临时占用磁盘，不在内存中堆积数百万条录音。
        with train_path.open("rb") as train, stamp_path.open("rb") as stamps, \
                tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=tmp) as candidates:
            with closing(sqlite3.connect(str(Path(tmp) / "index.db"))) as db, \
                    (stage / "skipped.jsonl").open("w", encoding="utf-8", newline="\n") as skipped:
                print(f"[建立语种索引] {stamp_path}", flush=True)
                counts = Counter()
                index_timestamps(db, stamps, root, True, counts)
                report.update(counts)
                print(f"[匹配训练集] {train_path}", flush=True)
                # 位置规划与录音抽样使用独立随机流，调整规划权重不扰动录音抽样。
                report.update(scan(train, stamps, db, train_path.parent, candidates, skipped,
                                   random.Random(f"plan:{seed}")))
            report.update(export(train, candidates, stage, report["eligible"], percent, seed))
        if [fingerprint(p) for p in inputs] != before:
            raise RuntimeError("输入文件在运行中被修改，已取消输出")
        (stage / "stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
        if out.is_dir():
            for path in stage.iterdir():
                path.rename(out / path.name)
        else:
            stage.rename(out)
    print(f"[完成] 入选 {report['selected']:,} 条，待翻译 {report['translation_texts']:,} 段，目录 {out}")
    print(f"[翻译方向] {report['directions']}\n[跳过原因] {report['skipped']}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, nargs="?", default=TRAIN_JSONL, help="上轮最终 SFT JSONL")
    parser.add_argument("timestamps", type=Path, nargs="?", default=TIMESTAMP_JSONL, help="对应的原始时间戳 JSONL")
    parser.add_argument("output", type=Path, nargs="?", help="保存规划结果的新目录")
    parser.add_argument("--audio-root", type=Path, default=AUDIO_ROOT, help="原始标注中的相对音频路径根目录")
    parser.add_argument("--seed", type=int, default=SEED, help="固定抽样和位置规划种子")
    parser.add_argument("--percent", type=int, default=PERCENT, help="合格训练行抽样比例，默认 15")
    args = parser.parse_args()
    print("[旧版] 此脚本仅用于复现多轮计划。单轮对齐和混元分片请运行 translate_pipeline.py。", file=sys.stderr)
    out = args.output or (OUTPUT_DIR if args.train == TRAIN_JSONL else args.train.parent / "translation_plan")
    run(args.train, args.timestamps, out, seed=args.seed, percent=args.percent, audio_root=args.audio_root)


if __name__ == "__main__":
    main()
