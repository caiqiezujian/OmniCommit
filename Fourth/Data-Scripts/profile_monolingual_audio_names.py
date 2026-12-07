#!/usr/bin/env python3
"""检查时间戳 JSONL 中单语记录的音频文件名。只读 JSONL，不需要 WAV 或模型。"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import json
import os
from pathlib import Path
import random
import re
import sqlite3
from tempfile import TemporaryDirectory


# 直接运行 python3 本文件。输出 JSON 报告及临时磁盘索引均在输入旁边。
INPUT_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/timestamps_filter.jsonl")
REPORT_JSON = INPUT_JSONL.with_suffix(".mono_audio_names.json")
PRINT_EVERY = 50000
EXAMPLES_PER_PATTERN = 10
GROUPS_PER_LANGUAGE = 6
SEED = 20261207

LANGUAGE_TAG = re.compile(r"<([A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*)>")


def reject_constant(value):
    raise ValueError(f"非法 JSON 数值 {value}")


def assistant_languages(row):
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        raise ValueError("记录须包含 messages 列表")
    languages = set()
    for message in row["messages"]:
        if not isinstance(message, dict):
            raise ValueError("messages 含非对象")
        if message.get("role") == "assistant":
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("assistant.content 须为字符串")
            languages.update(tag.lower() for tag in LANGUAGE_TAG.findall(content))
    return languages


_NAME_RANGE = re.compile(r"(.+)_([0-9]+(?:\.[0-9]+)?)_([0-9]+(?:\.[0-9]+)?)\Z")
_NAME_HASH_CLOCK = re.compile(r"([^#]+)#[0-9]{2}-[0-5][0-9]-[0-5][0-9](?:_[0-9]+)+\Z")
_NAME_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
_NAME_AUDIO_EXT = re.compile(r"\.(?:wav|wave|flac|mp3|m4a|mp4|ogg|opus|aac|aif|aiff|webm|wma)\Z", re.I)


def describe_name(filename):
    """返回命名外观、候选源名、原始区间字串以及是否带 acoustic_ 前缀。"""
    stem = _NAME_AUDIO_EXT.sub("", filename)
    acoustic = stem.lower().startswith("acoustic_")
    if acoustic:
        stem = stem[len("acoustic_"):]

    match = _NAME_HASH_CLOCK.fullmatch(stem)
    if match:
        # 该格式有时还带四个数字。其单位和含义未经验证。
        return "hash_clock", match[1], None, acoustic

    match = _NAME_RANGE.fullmatch(stem)
    if match and ("." in match[2] or "." in match[3]):
        prefix, start, end = match.groups()
        if Decimal(start) < Decimal(end):
            return "decimal_range", prefix, (start, end), acoustic
        return "invalid_decimal_range", None, None, acoustic

    if _NAME_UUID.fullmatch(stem):
        return "uuid", None, None, acoustic
    first_id = _NAME_UUID.match(stem)
    if first_id and stem[first_id.end():].startswith(("-", "_")):
        return "uuid_with_suffix", None, None, acoustic
    if re.fullmatch(r"cs_[0-9]+", stem, re.I):
        return "cs_index", None, None, acoustic
    if match:
        # file_01_23 既可能是整数时间戳，也可能是会议号和编号。
        return "integer_pair_unverified", None, None, acoustic
    if stem.isascii() and stem.isdecimal():
        return "numeric_id", None, None, acoustic
    if re.fullmatch(r"(?:[0-9a-f]{16}|[0-9a-f]{32}|[0-9a-f]{40}|[0-9a-f]{64})", stem, re.I):
        return "hex_id", None, None, acoustic
    if re.search(r"[_-][0-9]+\Z", stem):
        return "trailing_index", None, None, acoustic
    return "other", None, None, acoustic


PATTERN_LABELS = {
    "decimal_range": "来源前缀_开始_结束（含小数）",
    "invalid_decimal_range": "小数区间倒序或起止相同",
    "hash_clock": "来源前缀#时-分-秒_数字后缀",
    "integer_pair_unverified": "两段整数后缀（可能是时间，也可能是编号）",
    "uuid": "UUID", "uuid_with_suffix": "UUID 带后缀", "cs_index": "cs_序号",
    "numeric_id": "纯数字", "hex_id": "十六进制 ID 外观",
    "trailing_index": "末尾单个数字编号", "other": "其他命名",
}


def interval_key(value):
    # 等价写法 01.20、1.2 计作同一个位置，保留样例文件名本身的写法。
    whole, _, fraction = value.partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    return whole + "." + fraction if fraction else whole


def keep_example(examples, number_seen, value, rng):
    """每组等概率保留真实例子，避免只看到文件开头的一个数据来源。"""
    if len(examples) < EXAMPLES_PER_PATTERN:
        examples.append(value)
    else:
        slot = rng.randrange(number_seen)
        if slot < EXAMPLES_PER_PATTERN:
            examples[slot] = value


def family_summary(db, language):
    # 一个区间只写一次，因此同一路径的重复行、同区间不同副本不会被当作多个切片。
    summary = dict(candidate_keys_in_directory=0, keys_with_multiple_intervals=0,
                   distinct_intervals_in_these_keys=0)
    siblings = []
    groups = db.execute("""
        SELECT directory, source, count(*) AS n FROM clips WHERE lang=?
        GROUP BY directory, source ORDER BY n DESC, directory, source
    """, (language,))
    for directory, source, n in groups:
        summary["candidate_keys_in_directory"] += 1
        if n < 2:
            continue
        summary["keys_with_multiple_intervals"] += 1
        summary["distinct_intervals_in_these_keys"] += n
        if len(siblings) < GROUPS_PER_LANGUAGE:
            names = db.execute("""
                SELECT name, lo, hi, line FROM clips
                WHERE lang=? AND directory=? AND source=?
                ORDER BY CAST(lo AS REAL), CAST(hi AS REAL) LIMIT 4
            """, (language, directory, source))
            siblings.append(dict(directory=directory, source_candidate=source, distinct_intervals=n,
                                 examples=[dict(filename=f, start=a, end=b, line=i) for f,a,b,i in names]))
    # 不同目录里的同名来源可能是分片、拷贝或撞名；单列供人工核对。
    cross = db.execute("""
        SELECT source, COUNT(DISTINCT directory) AS dirs, MIN(directory), MAX(directory)
        FROM clips WHERE lang=? GROUP BY source HAVING COUNT(DISTINCT directory)>1
        ORDER BY dirs DESC, source LIMIT ?
    """, (language, GROUPS_PER_LANGUAGE))
    return dict(counts=summary, same_directory_examples=siblings,
                cross_directory_examples=[dict(source_candidate=s, directories=n, example_dirs=[a,b])
                                          for s,n,a,b in cross])


def analyze(input_path, report_path):
    input_path, report_path = Path(input_path), Path(report_path)
    if input_path.resolve() == report_path.resolve() or (report_path.exists() and input_path.samefile(report_path)):
        raise ValueError("输出报告不能与输入 JSONL 相同")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter(dict.fromkeys(("physical_lines", "blank", "valid_records", "invalid_records",
                                   "multilingual", "untagged", "monolingual", "invalid_audio_reference",
                                   "profiled_paths"), 0))
    mono = Counter()
    paths = Counter()
    patterns = defaultdict(Counter)
    noisy = Counter()
    synthetic = Counter()
    examples = defaultdict(list)
    issues = defaultdict(list)
    rng = random.Random(SEED)

    def record_issue(kind, number, detail):
        stats[kind] += 1
        if len(issues[kind]) < EXAMPLES_PER_PATTERN:
            issues[kind].append(dict(line=number, detail=detail))

    with TemporaryDirectory(prefix=".mono-name-", dir=report_path.parent) as tmp:
        db = sqlite3.connect(str(Path(tmp) / "groups.db"))
        try:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("""CREATE TABLE clips (
                lang TEXT, directory TEXT, source TEXT, lo TEXT, hi TEXT, name TEXT, line INTEGER,
                PRIMARY KEY(lang, directory, source, lo, hi)) WITHOUT ROWID""")
            with input_path.open("rb") as stream:
                for number, raw in enumerate(stream, 1):
                    stats["physical_lines"] += 1
                    if PRINT_EVERY and number % PRINT_EVERY == 0:
                        db.commit()
                        print(f"[扫描] 已到 {number:,} 行，已统计单语音频名 {stats['profiled_paths']:,} 条", flush=True)
                    if number == 1:
                        raw = raw.removeprefix(b"\xef\xbb\xbf")
                    if not raw.strip():
                        stats["blank"] += 1
                        continue
                    try:
                        row = json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
                        languages = assistant_languages(row)
                    except (TypeError, ValueError, RecursionError) as exc:
                        record_issue("invalid_records", number, str(exc))
                        continue
                    stats["valid_records"] += 1
                    if len(languages) != 1:
                        stats["multilingual" if languages else "untagged"] += 1
                        continue
                    language, = languages
                    mono[language] += 1
                    stats["monolingual"] += 1
                    refs = row.get("audios")
                    if not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], str):
                        record_issue("invalid_audio_reference", number, "单语记录需要一个原音频路径")
                        continue
                    path = refs[0].replace("\\", "/")
                    directory, _, filename = path.rpartition("/")
                    if (not filename.strip() or path.startswith("omnicommitaudio:") or "\x00" in path
                            or re.search(r"[\ud800-\udfff]", path)):
                        record_issue("invalid_audio_reference", number, "音频路径为空、无效或是重铸后的虚拟引用")
                        continue
                    pattern, candidate, bounds, is_noisy = describe_name(filename)
                    paths[language] += 1
                    stats["profiled_paths"] += 1
                    patterns[language][pattern] += 1
                    if is_noisy:
                        noisy[language] += 1
                    if row.get("synthesis"):
                        synthetic[language] += 1
                    sample = dict(line=number, filename=filename, path=refs[0], source_candidate=candidate)
                    if bounds:
                        sample["range_in_name"] = list(bounds)
                    keep_example(examples[language, pattern], patterns[language][pattern], sample, rng)
                    if candidate and bounds:
                        db.execute("INSERT OR IGNORE INTO clips VALUES (?,?,?,?,?,?,?)",
                                   (language, directory, candidate, interval_key(bounds[0]),
                                    interval_key(bounds[1]), filename, number))
            db.commit()
            per_language = {}
            for lang, total in mono.most_common():
                per_language[lang] = dict(monolingual_rows=total, profiled_paths=paths[lang],
                    acoustic_prefix_rows=noisy[lang], with_synthesis_metadata=synthetic[lang],
                    patterns=[dict(pattern=p, description=PATTERN_LABELS[p], rows=n, examples=examples[lang, p])
                              for p, n in patterns[lang].most_common()],
                    candidate_sources=family_summary(db, lang))
        finally:
            db.close()
        report = dict(input=str(input_path), counts=dict(stats), languages=per_language,
                      issue_examples=dict(issues), seed=SEED,
                      notes=["语种口径与原统计一致，仅依据所有 assistant.content 的标签。",
                             "每类计数按记录。文件名区间为候选解释，不代表实际对齐结果；未读取 WAV。",
                             "同目录候选按语种、目录、来源前缀及不同区间统计。跨目录重名仅供核查。",
                             "未知格式保留原名供人工判读。"])
        staged = Path(tmp) / "report.json"
        with staged.open("w", encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
            out.write("\n")
        os.replace(staged, report_path)
    return report


if __name__ == "__main__":
    report = analyze(INPUT_JSONL, REPORT_JSON)
    print("行数统计", report["counts"])
    for lang, data in report["languages"].items():
        print(f"\n[{lang}] 单语 {data['monolingual_rows']:,}，有音频名 {data['profiled_paths']:,}")
        for entry in data["patterns"]:
            print(f"  {entry['description']}  {entry['rows']:,}  {entry['examples'][0]['filename']}")
    print(f"\n完整报告 {REPORT_JSON}")
