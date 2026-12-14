#!/usr/bin/env python3
"""从训练集与时间戳的交集中，随机抽取标注有语种或说话人切换的录音供听审。"""
from array import array
from collections import Counter
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.timestamped_source import LANGUAGE, SPEAKER, TAG, tagged_spans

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


def timestamp_piece(stamp):
    """Use the marked parent once. Some older exports store attribution only in child spans."""
    raw = next((stamp[k] for k in ("source_text", "text", "text_plain")
                if isinstance(stamp.get(k), str) and stamp[k]), None)
    if raw is not None and TAG.search(raw):
        return raw
    children = stamp.get("spans")
    if isinstance(children, list) and children:
        parts = [timestamp_piece(child) for child in children if isinstance(child, dict)]
        if len(parts) != len(children) or any(part is None for part in parts):
            raise ValueError("missing timestamp child text")
        marked = "".join(parts)
        if raw is not None and TAG.sub("", marked) != raw:
            raise ValueError("timestamp child text differs from parent")
        return marked
    if raw is None:
        return None
    headers = "".join(f"<{stamp[k]}>" for k in ("language", "speaker") if stamp.get(k))
    return headers + raw


def timestamp_parts(row):
    """Return ordered timestamp records and their text, including old timing-only exports."""
    times = row.get("timestamps")
    if not isinstance(times, list) or not times or not all(isinstance(t, dict) for t in times):
        raise ValueError("missing timestamp segments")
    if any("index" in t for t in times):
        indices = [t.get("index") for t in times]
        if any(type(i) is not int for i in indices) or sorted(indices) != list(range(1, len(times) + 1)):
            raise ValueError("timestamp indices must cover 1..N")
        times = sorted(times, key=lambda t: t["index"])
    pieces = [timestamp_piece(t) for t in times]
    if None in pieces:
        # Legacy files have one timing-only record per output segment.
        annotation = row.get("output")
        if isinstance(annotation, str):
            annotation = json.loads(annotation)
        segments = annotation.get("segments") if isinstance(annotation, dict) else None
        if not isinstance(segments, list) or len(segments) != len(times):
            raise ValueError("no corresponding output segments for timing-only timestamps")
        for i, part in enumerate(pieces):
            if part is None:
                segment = segments[i]
                raw = segment.get("source_text") if isinstance(segment, dict) else None
                if not isinstance(raw, str) or not raw:
                    raise ValueError("missing text for timing-only timestamp")
                pieces[i] = timestamp_piece({**times[i], "source_text": raw})
    return times, pieces


def timestamp_transcript(row):
    times, pieces = timestamp_parts(row)
    marked = "".join(pieces)
    expected, languages = [], set()
    previous = None
    # A segment can mark only <zh> inline yet specify the new speaker in its metadata.
    # Use those explicit fields for selection without rewriting the displayed transcript.
    attributed = []
    for stamp, piece in zip(times, pieces):
        for field, pattern in (("language", LANGUAGE), ("speaker", SPEAKER)):
            value = stamp.get(field)
            if isinstance(value, str) and re.fullmatch(pattern, value) and not re.search(f"<{pattern}>", piece):
                attributed.append(f"<{value}>")
        attributed.append(piece)
    for language, speaker, body in tagged_spans("".join(attributed)):
        if body.strip():
            current = language, speaker
            if previous is not None and current != previous:
                expected.append(SPK_CHANGE)
            previous = current
            languages.add(language)
        expected.append(body)
    scene = None
    if len(languages) > 1:
        scene = "multilingual"
    elif SPK_CHANGE in expected:
        scene = "single_language_multispeaker"
    return marked, "".join(expected), scene


def compare_switches(text, reference):
    """Only compare marker positions when both transcripts have identical plain text."""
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
    stats = Counter(exported=0, drawn=0, unmatched=0, initial_draw_unmatched=0, skipped_no_switch=0)
    checks = Counter()
    scenes = Counter()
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
        print(f"[3/3] 从 {len(lines):,} 条训练行随机配对，目标 {count:,} 条时间戳有换人或换语种的录音", flush=True)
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
                marked, expected, scene = timestamp_transcript(annotation)
                if scene is None:
                    stats["skipped_no_switch"] += 1
                    continue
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
            check = compare_switches(text, expected)
            checks[check] += 1
            scenes[scene] += 1
            sample = stats["exported"] + 1
            local = f"audios/{sample:06d}{Path(source).suffix.lower()}"
            shutil.copyfile(key, out / local)
            raw_line(out_train, raw)
            raw_line(out_stamps, raw_stamp)
            write_line(review, {"sample": sample, **info, "timestamp_line": stamp_line,
                                "match": method, "audio": str(out / local), "timestamp_audio": annotation["audios"][0],
                                "supervised_end_seconds": refs[-1]["end"],
                                "train_text": text, "timestamp_text": marked, "train_switch_turns": switches,
                                "train_switch_count": text.count(SPK_CHANGE),
                                "timestamp_switch_count": expected.count(SPK_CHANGE),
                                "switch_check": check, "issues": issues})
            stats["exported"] = sample
            if sample % 100 == 0:
                print(f"[导出] {sample:,}/{count:,}，未配对 {stats['unmatched']:,}", flush=True)
    summary = dict(stats, requested=count, seed=seed, train_jsonl=str(train_path), timestamp_jsonl=str(stamp_path),
                   match_acoustic=match_acoustic, switch_checks=dict(checks), switch_scenes=dict(scenes),
                   complete=stats["exported"] == count)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[结束] 已导出 {stats['exported']:,}/{count:,}，多语种 {scenes['multilingual']:,}，"
          f"单语多说话人 {scenes['single_language_multispeaker']:,}，跳过无切换 {stats['skipped_no_switch']:,}，"
          f"未配对 {stats['unmatched']:,}。{out}",
          flush=True)
    return summary


if __name__ == "__main__":
    result = run(TRAIN_JSONL, TIMESTAMP_JSONL, OUTPUT_DIR, count=SAMPLE_COUNT, seed=SEED,
                 audio_root=AUDIO_ROOT, match_acoustic=MATCH_ACOUSTIC)
    sys.exit(0 if result["complete"] else 1)
