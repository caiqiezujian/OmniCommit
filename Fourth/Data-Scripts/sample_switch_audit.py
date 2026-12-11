#!/usr/bin/env python3
"""从 Fourth 最终训练行中随机抽取人工听审包。修改下面的路径后直接运行。"""
from array import array
from collections import Counter
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.timestamped_source import reference_spans

TRAIN_JSONL = Path("/data/yb/Code/OmniCommit/datasets/fourth_source_1s_new/train.1000ms.jsonl")
TIMESTAMP_JSONL = Path("/data/yb/Code/OmniCommit/datasets/timestamped.jsonl")
OUTPUT_DIR = Path("/data/yb/Code/OmniCommit/datasets/switch_audit_3000")
SAMPLE_COUNT = 3000
SEED = 42
AUDIO_ROOT = None  # 时间戳 audios[0] 为相对路径时，填原 recast 的 --audio-root；默认相对于时间戳文件。
MATCH_ACOUSTIC = False  # 确认是 augment_noisy_sft 的数据可开启，允许用唯一的去前缀原文件名关联。


def records(source):
    offset = 0
    for line, raw in enumerate(source, 1):
        if raw.strip():
            yield line, offset, raw
        offset += len(raw)


def path_key(path, root):
    if not isinstance(path, str) or not path.strip():
        raise ValueError("missing audio path")
    return os.path.normcase(os.path.abspath(os.path.join(root, path)))


def index_timestamps(db, source, root, acoustic, stats):
    db.execute("CREATE TABLE stamps (path TEXT, name TEXT, pos INTEGER, line INTEGER)")

    def entries():
        for line, offset, raw in records(source):
            stats["timestamp_rows"] += 1
            if line % 100000 == 0:
                print(f"[时间戳] {line:,} 行", flush=True)
            try:
                row = json.loads(raw)
                paths = row.get("audios") if isinstance(row, dict) else None
                if not isinstance(paths, list) or len(paths) != 1:
                    raise ValueError("expected one source audio")
                key = path_key(paths[0], root)
            except (ValueError, UnicodeError):
                stats["unindexable_timestamp_rows"] += 1
                continue
            yield key, os.path.basename(key) if acoustic else None, offset, line

    db.executemany("INSERT INTO stamps VALUES (?,?,?,?)", entries())
    db.execute("CREATE INDEX stamp_path ON stamps(path)")
    if acoustic:
        db.execute("CREATE INDEX stamp_name ON stamps(name)")
    db.commit()


def lookup(db, key, acoustic):
    hits = db.execute("SELECT pos,line FROM stamps WHERE path=? LIMIT 2", (key,)).fetchall()
    method = "exact_path"
    name = os.path.basename(key)
    if not hits and acoustic and name.startswith("acoustic_"):
        clean_name = name.removeprefix("acoustic_")
        hits = db.execute("SELECT pos,line FROM stamps WHERE name=? LIMIT 2", (clean_name,)).fetchall()
        method = "unique_clean_basename"
    if len(hits) > 1:
        raise ValueError(f"ambiguous timestamps ({method}), first candidate lines {hits[0][1]}, {hits[1][1]}")
    if not hits:
        raise ValueError("no matching timestamp row")
    offset, line = hits[0]
    return offset, line, method


def train_transcript(row, refs):
    """Read labels exactly as stored, even if their placement is wrong."""
    texts, switches, issues = [], [], []
    turn = 0
    end_turn = False
    messages = row.get("messages")
    if not isinstance(messages, list):
        return "", [], ["missing messages array; see train.jsonl"]
    for msg in messages:
        if not isinstance(msg, dict):
            issues.append("invalid message")
            continue
        role, value = msg.get("role"), msg.get("content")
        if role == "user":
            end_turn = value == EOS
            if value == "<audio>":
                turn += 1
        if role != "assistant" or value == WAIT:
            continue
        if not isinstance(value, str) or not value.startswith(DIRECT):
            issues.append(f"turn {turn}: unexpected assistant reply; see train.jsonl")
            continue
        body = value[len(DIRECT):]
        texts.append(body)
        if end_turn:
            issues.append("DIRECT after end_of_audio")
        if SPK_CHANGE in body:
            ref = refs[turn - 1] if 1 <= turn <= len(refs) and not end_turn else {}
            switches.append({"turn": turn, "start_seconds": ref.get("start"), "end_seconds": ref.get("end"),
                             "text": body, "markers": body.count(SPK_CHANGE)})
    if turn != len(refs):
        issues.append("audio turn count differs from audio references")
    return "".join(texts), switches, issues


def reference_transcript(row):
    pieces = []
    last = None
    for language, speaker, body in reference_spans(row):
        if body.strip():
            current = (language, speaker)
            if last is not None and last != current:
                pieces.append(SPK_CHANGE)
            last = current
        pieces.append(body)
    return "".join(pieces)


def compare_switches(text, reference):
    """Only compare marker positions when both transcripts have identical plain text."""
    if reference is None:
        return "no_reference"
    if text.count(SPK_CHANGE) != reference.count(SPK_CHANGE):
        return "count_mismatch"
    if text == reference:
        return "match"
    if text.replace(SPK_CHANGE, "") == reference.replace(SPK_CHANGE, ""):
        return "position_mismatch"
    return "text_differs"


def raw_line(stream, raw):
    stream.write(raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n") + b"\n")


def write_line(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False) + "\n")


def run(train_jsonl, timestamp_jsonl, output_dir, *, count=3000, seed=42, audio_root=None, match_acoustic=False):
    train_path, stamp_path = (Path(p).resolve(strict=True) for p in (train_jsonl, timestamp_jsonl))
    out = Path(output_dir).resolve()
    if count < 1 or train_path == stamp_path:
        raise ValueError("需要两个不同的输入文件，且抽样数量必须为正数")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"请选择空的输出目录：{out}")
    (out / "audios").mkdir()
    root = Path(audio_root).resolve() if audio_root is not None else stamp_path.parent
    rng = random.Random(seed)
    stats = Counter(exported=0, drawn=0, unmatched=0, initial_draw_unmatched=0)
    checks = Counter()
    with ExitStack() as stack:
        train = stack.enter_context(train_path.open("rb"))
        stamps = stack.enter_context(stamp_path.open("rb"))
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=out))
        db = stack.enter_context(closing(sqlite3.connect(str(Path(tmp) / "paths.sqlite"))))
        print("[1/3] 扫描时间戳，建立临时路径索引", flush=True)
        index_timestamps(db, stamps, root, match_acoustic, stats)
        print("[2/3] 扫描训练行，记录字节位置", flush=True)
        offsets, lines = array("Q"), array("Q")
        for line, offset, _ in records(train):
            offsets.append(offset)
            lines.append(line)
            if line % 100000 == 0:
                print(f"[训练集] {line:,} 行", flush=True)
        stats["train_rows"] = len(lines)
        out_train, out_stamps = (stack.enter_context((out / f).open("xb")) for f in ("train.jsonl", "timestamps.jsonl"))
        review, misses = (stack.enter_context((out / f).open("x", encoding="utf-8")) for f in ("review.jsonl", "unmatched.jsonl"))
        print(f"[3/3] 从 {len(lines):,} 条非空训练行随机抽取，目标 {count:,} 条配对音频", flush=True)
        while lines and stats["exported"] < count:
            # Partial Fisher-Yates: uniform draws without replacement, including all-WAIT rows.
            i = rng.randrange(len(lines))
            train.seek(offsets[i])
            line = lines[i]
            offsets[i], lines[i] = offsets[-1], lines[-1]
            offsets.pop()
            lines.pop()
            raw = train.readline()
            stats["drawn"] += 1
            if stats["drawn"] % 10000 == 0:
                print(f"[配对] 已抽 {stats['drawn']:,}，已导出 {stats['exported']:,}", flush=True)
            info = {"draw": stats["drawn"], "train_line": line}
            try:
                row = json.loads(raw)
                if not isinstance(row, dict) or not isinstance(row.get("audios"), list) or not row["audios"]:
                    raise ValueError("missing virtual audio references")
                refs = [decode_chunk_ref(ref) for ref in row["audios"]]
                source = refs[0]["path"]
                info["train_audio"] = source
                if any(ref["path"] != source for ref in refs):
                    raise ValueError("audio turns refer to multiple WAVs")
                key = path_key(source, train_path.parent)
                offset, stamp_line, method = lookup(db, key, match_acoustic)
                stamps.seek(offset)
                raw_stamp = stamps.readline()
                annotation = json.loads(raw_stamp)
                if not isinstance(annotation.get("timestamps"), list):
                    raise ValueError(f"timestamp row {stamp_line} lacks timestamps array")
                if not Path(key).is_file():
                    raise FileNotFoundError(f"missing training WAV: {key}")
            except (ValueError, FileNotFoundError) as exc:
                stats["unmatched"] += 1
                stats["initial_draw_unmatched"] += int(stats["drawn"] <= count)
                write_line(misses, {**info, "reason": str(exc)})
                continue
            text, switches, issues = train_transcript(row, refs)
            meta = row.get("recast")
            if isinstance(meta, dict) and meta.get("source_audio", source) != source:
                issues.append("recast.source_audio differs from the WAV used by the audio turns")
            try:
                reference = reference_transcript(annotation)
            except (ValueError, TypeError, KeyError) as exc:
                reference = None
                issues.append(f"reference transcript: {exc}")
            check = compare_switches(text, reference)
            checks[check] += 1
            sample = stats["exported"] + 1
            local = f"audios/{sample:06d}{Path(source).suffix.lower()}"
            shutil.copyfile(key, out / local)
            raw_line(out_train, raw)
            raw_line(out_stamps, raw_stamp)
            write_line(review, {"sample": sample, **info, "timestamp_line": stamp_line,
                                "match": method, "audio": local, "timestamp_audio": annotation["audios"][0],
                                "supervised_end_seconds": refs[-1]["end"],
                                "train_text": text, "reference_text": reference, "train_switch_turns": switches,
                                "train_switch_count": text.count(SPK_CHANGE),
                                "reference_switch_count": reference.count(SPK_CHANGE) if reference is not None else None,
                                "switch_check": check, "issues": issues})
            stats["exported"] = sample
            if sample % 100 == 0:
                print(f"[导出] {sample:,}/{count:,}，未配对 {stats['unmatched']:,}", flush=True)
    summary = dict(stats, requested=count, seed=seed, train_jsonl=str(train_path), timestamp_jsonl=str(stamp_path),
                   match_acoustic=match_acoustic, switch_checks=dict(checks), complete=stats["exported"] == count)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[结束] 已导出 {stats['exported']:,}/{count:,}；抽到但未配对 {stats['unmatched']:,} 条。{out}", flush=True)
    return summary


if __name__ == "__main__":
    result = run(TRAIN_JSONL, TIMESTAMP_JSONL, OUTPUT_DIR, count=SAMPLE_COUNT, seed=SEED,
                 audio_root=AUDIO_ROOT, match_acoustic=MATCH_ACOUSTIC)
    sys.exit(0 if result["complete"] else 1)
