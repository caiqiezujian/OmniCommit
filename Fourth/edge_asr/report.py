"""Stream checked blocks into separate lists, statistics and a read-only Studio index."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing, ExitStack
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import orjson

from data_studio.edge_store import CATEGORIES, TOPICS
from zero_asr.checkpoint import result_file
from .plan import identity

# This DB is disposable until closed, validated and renamed. No writes to Studio.
SCHEMA = """
PRAGMA page_size=16384;
PRAGMA journal_mode=OFF;
PRAGMA synchronous=OFF;
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE hits(topic TEXT, clip_id INTEGER, PRIMARY KEY(topic,clip_id)) WITHOUT ROWID;
CREATE TABLE results(id INTEGER PRIMARY KEY, data BLOB);
"""
SIDES = ("head", "tail")


def gap_bucket(gap):
    if gap is None:
        return "unknown"
    if gap < 0:
        return "outside"
    return next((str(n) for n in (0, 160, 1000, 3000) if gap <= n), ">3000")


def topics(edges):
    yield "edge_all"
    if all(e["category"] == "consistent" for e in edges):
        yield "edge_ok"
    if any(e["category"] in ("review", "uncertain") for e in edges):
        yield "edge_review"
    if any(e["category"] == "error" for e in edges):
        yield "edge_error"
    for e in edges:
        if e["category"] == "suspect":
            yield "edge_" + e["side"]
        if e.get("gap_ms", 0) > 3000:
            yield "edge_leading" if e["side"] == "head" else "edge_trailing"


def results(root, part):
    count = 0
    with result_file(root, part).open("rb") as f:
        for raw in f:
            row = orjson.loads(raw)
            edges = row["edges"]
            if (not raw.endswith(b"\n") or row["line"] != part["first"] + count
                    or [e["side"] for e in edges] != list(SIDES)
                    or any(e["category"] not in CATEGORIES for e in edges)):
                raise ValueError(f"分片 {part['id']} 结果异常，请检查该分片")
            yield raw, row
            count += 1
    if count != part["count"]:
        raise ValueError(f"分片 {part['id']} 结果行数异常，未发布报告")


def describe(s):
    parts = ["# 录音首尾短窗复核", "", f"输入清单 `{s['source'][0]}`\n",
             f"本次{'试跑' if s['pilot'] else '全量'}覆盖 {s['rows']:,} / {s['total']:,} 条录音。"
             f"送模 {s['clips']:,} 个窗口，相同首尾窗口只转录一次。", "",
             "按首个和末个外层时间戳定位。只比对靠录音外侧的文字，内侧允许截断。"
             "识别差异是复听线索。首尾未标注时长和音量无法确定其中是否有人声。", "",
             "| 位置 | 边缘一致 | 疑似标注多字 | 待判断 | 证据不足 | 检查失败 | 未标注超 3 秒 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k, label in zip(SIDES, ("开头", "末尾")):
        d = s["sides"][k]
        a = d["categories"]
        parts.append(f"| {label} | {a['consistent']:,} | {a['suspect']:,} | {a['review']:,} | "
                     f"{a['uncertain']:,} | {a['error']:,} | {d['gap_ms'].get('>3000',0):,} |")
    counts = s["counts"]
    parts += ["", f"首尾均一致 {counts['edge_ok']:,} 条。任一端疑似标注多字 {s['suspect_rows']:,} 条，"
              f"其中两端都疑似 {s['both_suspect']:,} 条。至少一端检查失败 {counts['edge_error']:,} 条。",
              f"使用独立干声 {s['tracks'].get('clean',0):,} 条，干声不可用回退混音 {s['tracks'].get('mix',0):,} 条，"
              f"使用清单音频 {s['tracks'].get('source',0):,} 条。", "",
              "## 首段前和末段后的未标注区间", "",
              "| 位置 | 0 ms | (0,160] ms | (160,1000] ms | (1,3] 秒 | >3 秒 | 越界 | 未知 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in zip(SIDES, ("首段前", "末段后")):
        gaps = s["sides"][k]["gap_ms"]
        bins = ("0", "160", "1000", "3000", ">3000", "outside", "unknown")
        parts.append("| " + label + " | " + " | ".join(f"{gaps.get(b,0):,}" for b in bins) + " |")
    parts += ["", "音量只测紧邻标注的最多 5 秒，记录每 20 ms 的均方根峰值。"
              "详情见 summary.json，按语种统计使用标注语种。",
              "suspects.jsonl、review.jsonl、errors.jsonl 各文件按录音去重，文件之间可重叠。"
              "网站加载 edges.sqlite3 可直接试听和对照。原始数据未改动。"]
    return "\n".join(parts) + "\n"


def _side_stats():
    return dict(categories=Counter(dict.fromkeys(sorted(CATEGORIES), 0)), gap_ms=Counter(),
                languages=defaultdict(Counter), peak_dbfs=Counter(), partial_ref=0, language_mismatch=0)


def _update(stats, e):
    cat = e["category"]
    stats["categories"][cat] += 1
    stats["gap_ms"][gap_bucket(e.get("gap_ms"))] += 1
    stats["languages"][e.get("lang") or "?"][cat] += 1
    stats["partial_ref"] += int(e.get("partial_ref", False))
    stats["language_mismatch"] += int(e.get("language_mismatch", False))
    if "pad_peak_dbfs" in e:
        v = e["pad_peak_dbfs"]
        stats["peak_dbfs"]["<-60" if v < -60 else "[-60,-40)" if v < -40 else ">=-40"] += 1


def publish(args, src, plan, parts):
    root = args.output_dir
    mode = "pilot" if args.pilot else "full"
    dest = root / mode
    counts = Counter(dict.fromkeys(TOPICS, 0))
    stats = dict(version=1, **{k: plan["identity"][k] for k in
                                ("source", "provenance", "audio_root", "context_ms", "pad_ms")},
                 total=plan["rows"], pilot=args.pilot, rows=0, counts=counts, clips=0,
                 suspect_rows=0, both_suspect=0, tracks=Counter(), sides={k: _side_stats() for k in SIDES})
    with TemporaryDirectory(dir=root) as tmp, ExitStack() as files:
        stage = Path(tmp)
        db = files.enter_context(closing(sqlite3.connect(stage / "edges.sqlite3")))
        db.executescript(SCHEMA)
        out = {k: files.enter_context((stage/(k+".jsonl")).open("wb", buffering=1<<20))
               for k in ("suspects", "review", "errors", "examples")}
        examples = Counter()
        for i, part in enumerate(parts, 1):
            data, hits = [], []
            for raw, row in results(root, part):
                n, edges = row["line"], row["edges"]
                tags = set(topics(edges))
                data.append((n, raw))
                hits.extend((t, n) for t in tags)
                counts.update(tags)
                stats["rows"] += 1
                stats["clips"] += row["clips"]
                stats["tracks"][edges[0].get("track", "unavailable")] += 1
                for e in edges:
                    _update(stats["sides"][e["side"]], e)
                if "edge_head" in tags or "edge_tail" in tags:
                    stats["suspect_rows"] += 1
                    stats["both_suspect"] += int("edge_head" in tags and "edge_tail" in tags)
                    out["suspects"].write(raw)
                if "edge_review" in tags:
                    out["review"].write(raw)
                if "edge_error" in tags:
                    out["errors"].write(raw)
                if any(examples[t] < 12 for t in tags):
                    examples.update(tags)
                    out["examples"].write(raw)
            with db:
                db.executemany("INSERT INTO results VALUES (?,?)", data)
                db.executemany("INSERT INTO hits VALUES (?,?)", hits)
            if i % 100 == 0 or i == len(parts):
                print(f"[汇总] {i:,}/{len(parts):,} 片，已读 {stats['rows']:,} 条", flush=True)
        if identity(args, src) != plan["identity"]:
            raise ValueError("输入在处理期间发生变化，未发布报告，请换目录重跑")
        serialized = orjson.dumps(stats, option=orjson.OPT_INDENT_2)
        with db:
            db.execute("INSERT INTO meta VALUES ('summary',?)", (serialized.decode(),))
        files.close()
        (stage / "summary.json").write_bytes(serialized+b"\n")
        (stage / "report.md").write_text(describe(stats), encoding="utf-8")
        dest.mkdir(exist_ok=True)
        for path in sorted(stage.iterdir()):
            path.replace(dest / path.name)
    print(f"[完成] {stats['rows']:,} 条，开头疑似 {counts['edge_head']:,}，末尾疑似 {counts['edge_tail']:,}，"
          f"检查失败 {counts['edge_error']:,}。报告 {dest/'report.md'}，审听 {dest/'edges.sqlite3'}", flush=True)
    return stats
