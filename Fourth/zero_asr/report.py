"""Summarize positions separately from unique rows in the timestamp manifest."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from data_studio.sources import audio_name
from .checkpoint import line, results, sources
from .compare import REASONS

LABELS = {
    "suspect_early": "疑似切早，左侧末字进入右侧或后移得到支持",
    "suspect_late": "疑似切晚，右侧起始进入左侧或前移得到支持",
    "review": "边界有差异，方向不确定或证据冲突",
    "uncertain": "短片段、语种、数字或文本证据不足",
    "consistent": "未见明显边界差异",
    "invalid_window": "参考窗口不适合独立转录",
    "audio_error": "音频读取或长度异常",
    "asr_error": "原位转录异常",
}
SUSPECT = {"suspect_early", "suspect_late"}
ERRORS = {"invalid_window", "audio_error", "asr_error"}
FILES = ("all", "suspects", "suspect_rows", "review", "pause_clues", "errors", "examples")


def markdown(s):
    n, c, t = s["events"], s["categories"], s["tracks"]
    share = f"占已转录位置的 {s['suspect_pct']}" if s["checked"] else "没有可计算比例的双侧转录"
    lines = [
        "# 零间隔语种切换复核" + (" · 试跑" if s["pilot"] else " · 全量候选"),
        "", f"位置清单 `{s['events_file']}`  ", f"时间戳 `{s['timestamps']}`", "",
        f"本报告覆盖 {n:,} / {s['total_events']:,} 处，共 {s['rows']:,} 条时间戳记录。"
        f"其中 {s['checked']:,} 处取得原位双侧转录结果，{s['errors']:,} 处未能完成。",
        f"优先复核 {s['suspects']:,} 处，{share}，"
        f"涉及 {s['suspect_rows']:,} 条记录。录音按时间戳行号去重，单条可涉及多个类别。",
        "", f"干声 {t.get('clean',0):,} 处，混音回退 {t.get('mix',0):,} 处，"
        f"无独立干声映射的主轨 {t.get('source',0):,} 处，未读取 {t.get('unavailable',0):,} 处。",
        f"共请求转录 {s['clips']:,} 个片段（不计底层重试），"
        f"{s['probed']:,} 处追加移位对照，{s['probe_errors']:,} 个移位方向转录失败。",
        "", "| 结论 | 切换点 | 涉及记录 |", "|---|---:|---:|",
        *(f"| {title} | {c[k]:,} | {s['rows_by_category'][k]:,} |" for k,title in LABELS.items()),
        "", "## 按语种方向统计切换点", "",
        "| 方向 | 总数 | 疑似切早 | 疑似切晚 | 待判断 | 证据不足 | 未见异常 | 未完成 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair, counts in sorted(s["pairs"].items(), key=lambda kv: -sum(kv[1].values())):
        nums = [sum(counts.values()), *(counts.get(k,0) for k in LABELS if k not in ERRORS),
                sum(counts.get(k,0) for k in ERRORS)]
        lines.append(f"| {pair} | " + " | ".join(f"{x:,}" for x in nums) + " |")
    lines += ["", "## 标注、能量与合成信息（按位置，可重叠）", "",
              "| 已有线索 | 位置数 | 疑似切早或切晚 | 未见明显边界差异 |",
              "|---|---:|---:|---:|"]
    for tag, name in (("zero_quiet","切点连续低能量 ≥80 ms"), ("clip_pause","合成帧存在正间隔"),
                      ("short_zero_hint","已缩短且旧标注参考间隔 200～400 ms"), ("period","左侧普通句号")):
        group = s["contexts"].get(tag, {})
        lines.append(f"| {name} | {sum(group.values()):,} | {sum(group.get(k,0) for k in SUSPECT):,} "
                     f"| {group.get('consistent',0):,} |")
    lines += ["", "## 证据（可重叠）", ""]
    for k, v in s["reasons"].most_common():
        lines.append(f"- {REASONS[k]} {v:,} 处")
    lines += [
        "", "## 解读", "",
        "- 只检查清单中的切换点，试跑按文件位置分块选取。比例不代表整个语料的标注错误率。",
        "- 对照两边独立识别的末尾和开头。疑似方向表示文本线索，移位量不代表标注应移动的毫秒数。",
        "- 语音交叠、静音、口音和短词都可能影响识别。即使文本一致，也不能断定切点精确。",
        f"- pause_clues.jsonl 单列未见明显文字边界差异且有低能量或合成帧间隔线索的 {s['pause_clues']:,} 处。",
        "- suspects.jsonl 提供逐点证据，suspect_rows.jsonl 为对应原始行。review.jsonl 单列待判断或证据不足的位置。",
        "- errors.jsonl 单列未完成位置，all.jsonl 覆盖全部受检位置。原始音频和标注未改写。",
    ]
    return "\n".join(lines) + "\n"


def publish(args, plan, parts):
    root = args.output_dir
    target = root / ("pilot" if args.pilot else "full")
    target.mkdir(exist_ok=True)
    categories, by_row = Counter(dict.fromkeys(LABELS, 0)), Counter(dict.fromkeys(LABELS, 0))
    tracks, reasons, counts = Counter(), Counter(), Counter()
    pairs, grades, contexts = (defaultdict(Counter) for _ in range(3))
    last, last_suspect, seen = None, None, set()
    with TemporaryDirectory(dir=target) as tmp:
        folder = Path(tmp)
        with ExitStack() as stack:
            out = {k: stack.enter_context((folder / (k+".jsonl")).open("wb")) for k in FILES}
            src = stack.enter_context(args.timestamps.open("rb"))
            for row, offset in results(root, parts):
                k = row["category"]
                number = row["line"]
                if number != last:
                    counts["rows"] += 1
                    last, seen = number, set()
                if k not in seen:
                    by_row[k] += 1
                    seen.add(k)
                categories[k] += 1
                tracks[row["track"]] += 1
                reasons.update(row.get("reasons", ()))
                pairs[row["left"]["lang"] + "→" + row["right"]["lang"]][k] += 1
                grades[row.get("grade") or "?"][k] += 1
                for tag in ("period", "zero_quiet", "short_zero", "short_zero_hint"):
                    if tag in row["keys"]:
                        contexts[tag][k] += 1
                clip_pause = (row.get("clip_gap_ms") or 0) > 0
                if clip_pause:
                    contexts["clip_pause"][k] += 1
                counts["clips"] += row["clips"]
                counts["probed"] += bool(row.get("probe_asr"))
                counts["probe_errors"] += row.get("probe_errors", 0)
                raw = line(row)
                out["all"].write(raw)
                if categories[k] <= 10:
                    out["examples"].write(raw)
                if k in SUSPECT:
                    out["suspects"].write(raw)
                    if last_suspect != number:
                        last_suspect = number
                        counts["suspect_rows"] += 1
                        src.seek(offset)
                        original = src.readline().removeprefix(b"\xef\xbb\xbf")
                        if audio_name(orjson.loads(original)) != row["audio"]:
                            raise ValueError(f"时间戳第 {number} 行与切换点音频不一致")
                        out["suspect_rows"].write(original.rstrip(b"\r\n")+b"\n")
                elif k in ERRORS:
                    out["errors"].write(raw)
                elif k in ("review", "uncertain"):
                    out["review"].write(raw)
                elif k == "consistent" and ("zero_quiet" in row["keys"] or clip_pause):
                    out["pause_clues"].write(raw)
                    counts["pause_clues"] += 1
        n = sum(categories.values())
        if n != sum(p["count"] for p in parts) or sources(args) != plan["signature"]:
            raise ValueError("输入或覆盖数改变，已停止发布报告")
        errors = sum(categories[k] for k in ERRORS)
        suspects = sum(categories[k] for k in SUSPECT)
        s = dict(events_file=str(args.events), timestamps=str(args.timestamps), pilot=args.pilot,
                 total_events=plan["count"], total_rows=plan["recordings"], events=n, rows=counts["rows"],
                 checked=n-errors, errors=errors, suspects=suspects, suspect_rows=counts["suspect_rows"],
                 suspect_pct=f"{100*suspects/(n-errors):.2f}%" if n > errors else None,
                 pause_clues=counts["pause_clues"],
                 clips=counts["clips"], probed=counts["probed"], probe_errors=counts["probe_errors"],
                 categories=categories, rows_by_category=by_row, pairs=dict(pairs), tracks=tracks,
                 reasons=reasons, grades=dict(grades), contexts=dict(contexts), shift_ms=args.shift_ms)
        (folder / "report.md").write_text(markdown(s), encoding="utf-8")
        (folder / "summary.json").write_bytes(orjson.dumps(s, option=orjson.OPT_INDENT_2))
        for name in (*[k+".jsonl" for k in FILES], "report.md", "summary.json"):
            (folder / name).replace(target / name)
    print(f"[完成] 共 {n:,} 处，疑似 {suspects:,} 处，涉及 {s['suspect_rows']:,} 条录音，"
          f"未完成 {errors:,} 处。报告 {target / 'report.md'}", flush=True)
    if n and not s["checked"]:
        print("[警告] 没有取得双侧转录，不能据此判断质量。请先查 errors.jsonl，修复后换新的 --output-dir。")
    return s
