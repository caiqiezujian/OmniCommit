"""Stream one decision per reviewed recording, with a bounded, reproducible sample."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from contextlib import ExitStack
from hashlib import blake2b
from pathlib import Path

import orjson

from .number_compare import STAGES, _pair
from .report import REASONS

ACTIONS = {"keep": "完整保留", "trim_tail": "去掉末块", "drop": "整条过滤", "review": "继续复核"}
SIDES = {"head": "head", "first_tail": "tail", "tail": "second"}
FIELDS = ("state", "reason", "ref_numbers", "asr_numbers", "matched_edge", "similarity", "itn_resolved")


def _counts():
    return Counter(dict.fromkeys(ACTIONS, 0))


def _validate(row, previous, min_keep_ms):
    n = row.get("line")
    if type(n) is not int or n <= previous:
        raise ValueError(f"原始行号无效、重复或乱序，{previous} 后读到 {n}")
    if row.get("action") not in ACTIONS:
        raise ValueError(f"第 {n} 行分类无效")
    if row["action"] != "trim_tail":
        if "trim" in row:
            raise ValueError(f"第 {n} 行不应有去尾区间")
        return
    try:
        trim, win = row["trim"], row["second"]
        start, end = trim["keep_audio_ms"]
        kept = trim["keep_blocks"]
        valid = (
            type(kept) is int
            and kept >= 1
            and type(trim["remove_block"]) is int
            and kept + 1 == trim["remove_block"] == win["block_count"]
            and isinstance(trim["remove_text"], str)
            and trim["remove_text"].strip()
            and trim["remove_text"] == win["blocks"][-1]
            and win["has_previous"]
            and not any(win.get(k) for k in ("error", "partial_ref", "overlap", "mixed_last"))
            and start == 0
            and type(end) in (int, float)
            and 0 < end == win["previous_end_ms"] <= win["last_start_ms"] < win["duration_ms"]
            and end - max(0, win["first_start_ms"]) >= min_keep_ms
        )
    except (TypeError, KeyError, IndexError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"第 {n} 行去尾证据或区间无效")


def _sample(row):
    # Only include known comparison fields. Errors can contain paths and tracebacks.
    meta = row["rejudge"]
    case = {key: row[key] for key in ("line", "action", "reason", "explanation")}
    case["lang"] = meta["lang"]
    case["previous_reason"] = meta["previous_reason"]
    pairs = {}
    for edge, stage in SIDES.items():
        if row.get(stage):
            pair = _pair(row[stage])
            pair["comparison"] = {k: v for k, v in (meta.get(edge) or {}).items() if k in FIELDS}
            pairs[stage] = pair
    case["pairs"] = pairs
    if "trim" in row:
        case["trim"] = {k: row["trim"][k] for k in ("keep_blocks", "keep_audio_ms", "remove_text")}
    return case


def _render(case):
    yield (
        f"## {ACTIONS[case['action']]} · {case['lang']} · 原始第 {case['line']} 行\n\n"
        f"{case['previous_reason']} → {case['reason']}　{case['explanation']}\n\n"
    )
    for stage, pair in case["pairs"].items():
        evidence = pair["comparison"]
        yield f"    {STAGES[stage]}  {evidence.get('state', '')}  {evidence.get('reason', '')}\n"
        ref = " | ".join(pair.get("blocks") or [pair["ref"]])
        for name, text in (("原文", ref), ("ASR ", pair["asr"])):
            yield f"    {name}  {' '.join(text.splitlines()) or '（无）'}\n"
        if evidence.get("ref_numbers") or evidence.get("asr_numbers"):
            a, b = (" / ".join(evidence.get(k, [])) or "∅" for k in ("ref_numbers", "asr_numbers"))
            yield f"    数字  {a} → {b}\n"
        yield "\n"
    if "trim" in case:
        trim = case["trim"]
        yield f"建议保留前 {trim['keep_blocks']} 块，训练区间 [0, {trim['keep_audio_ms'][1]} ms)。\n\n"


def _pct(n, total):
    return f"{n / total:.2%}" if total else "—"


def _table(title, groups, labels, resolved=None):
    yield f"## {title}"
    yield ""
    yield "| 分组 | 总数 | 完整保留 | 去掉末块 | 整条过滤 | 继续复核 |" + (
        " 数字差异消除 |" if resolved is not None else ""
    )
    yield "|---|---:|---:|---:|---:|---:|" + ("---:|" if resolved is not None else "")
    for key, counts in sorted(groups.items(), key=lambda item: -sum(item[1].values())):
        values = " | ".join(f"{counts[action]:,}" for action in ACTIONS)
        fixed = f" {sum(resolved[key].values()):,} |" if resolved is not None else ""
        yield f"| {labels.get(key, key)} | {sum(counts.values()):,} | {values} |{fixed}"
    yield ""


def _describe(s):
    total, usable, counts = s["total"], s["suggested_usable"], s["counts"]
    fixed = s["itn_resolved_by_action"]
    lines = [
        "# 首尾待复核录音重判",
        "",
        f"范围为{s['scope']}，共 {total:,} 条。复用已保存的 ASR 结果，无新增推理。按原行号计数，每条仅归一类。",
        f"建议可用 {usable:,} 条（{_pct(usable, total)}），含完整保留和去掉末块后可用。去尾后标注跨度至少 {s['min_keep_ms']:,} ms。",
        "",
        "| 规则建议 | 录音数 | 占全部待复核 | 其中数字差异消除 |",
        "|---|---:|---:|---:|",
        *(
            f"| {label} | {counts[k]:,} | {_pct(counts[k], total)} | {fixed[k]:,} |"
            for k, label in ACTIONS.items()
        ),
        "",
        f"数字差异消除 {s['itn_resolved']:,} 条，指开头或复跑末尾原先的数字序列有差异，新 ITN 后一致。两端重合只计一次。仅数字相同仍需检查边界和正文。",
        "规则判定不能验证真实发音。原清单、音频和训练数据保持不变。",
        "",
        *_table("按标注语种", s["by_language"], {}, s["itn_resolved_by_language"]),
        *_table(
            "原待复核原因与新去向",
            s["by_previous_reason"],
            {**REASONS, "invalid_prefix": "去尾后原标注无法核对"},
        ),
        *_table("本轮判定原因", s["by_reason"], s["reason_labels"]),
        f"examples.md 与 examples.jsonl 按动作、语种、最终原因组合各抽最多 {s['examples_per_group']} 条，共 {s['sample_rows']:,} 条。分享前请检查文本中的敏感内容。",
        "根目录的四份 JSONL 是原始行号对应的判定和证据。去尾建议只适用于最后一个完整外层语义块。",
    ]
    if s["export_timestamps"]:
        lines.append("本批对应的时间戳清单另存于 timestamps/，分为 keep、trim_tail、drop、review 四类。")
    return "\n".join(lines) + "\n"


def publish(folder: Path, rows: Iterable[dict], info: dict, examples: int) -> dict:
    """The caller provides an empty staging directory and publishes it atomically."""
    counts, fixed = _counts(), _counts()
    languages, resolved, old_reasons, reasons = (defaultdict(_counts) for _ in range(4))
    labels = {}
    samples = defaultdict(dict)
    previous = 0
    with ExitStack() as stack:
        streams = {k: stack.enter_context((folder / f"{k}.jsonl").open("xb")) for k in ACTIONS}
        for row in rows:
            _validate(row, previous, info["min_keep_ms"])
            n = previous = row["line"]
            action, reason, meta = row["action"], row["reason"], row["rejudge"]
            lang = meta["lang"]
            labels[reason] = row["explanation"]
            counts[action] += 1
            languages[lang][action] += 1
            old_reasons[meta["previous_reason"]][action] += 1
            reasons[reason][action] += 1
            changed = any((meta.get(side) or {}).get("itn_resolved") for side in ("head", "tail"))
            fixed[action] += int(changed)
            resolved[lang][action] += int(changed)
            streams[action].write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
            if examples:
                bucket = samples[action, lang, reason]
                rank = (blake2b(str(n).encode(), digest_size=8).digest(), n)
                if len(bucket) < examples or rank < max(bucket):
                    bucket[rank] = _sample(row)
                    if len(bucket) > examples:
                        del bucket[max(bucket)]
    if sum(counts.values()) != info["total"]:
        raise ValueError(f"重判共 {sum(counts.values()):,} 条，待复核应有 {info['total']:,} 条")

    with (
        (folder / "examples.jsonl").open("xb") as data,
        (folder / "examples.md").open("x", encoding="utf8") as md,
    ):
        md.write("# 原文与 ASR 对照\n\n竖线表示语义块边界。数字顺序为标注 → ASR，∅ 表示没有提取到数字。\n\n")
        for group in sorted(samples):
            for _, case in sorted(samples[group].items()):
                data.write(orjson.dumps(case, option=orjson.OPT_APPEND_NEWLINE))
                md.writelines(_render(case))

    summary = {
        **{k: info[k] for k in ("scope", "mode", "total", "workers", "min_keep_ms")},
        "export_timestamps": info.get("export_timestamps", False),
        "counts": counts,
        "suggested_usable": counts["keep"] + counts["trim_tail"],
        "itn_resolved": sum(fixed.values()),
        "itn_resolved_by_action": fixed,
        "itn_resolved_by_language": resolved,
        "by_language": languages,
        "by_previous_reason": old_reasons,
        "by_reason": reasons,
        "reason_labels": labels,
        "examples_per_group": examples,
        "sample_rows": sum(map(len, samples.values())),
    }
    (folder / "summary.json").write_bytes(
        orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
    )
    (folder / "report.md").write_text(_describe(summary), encoding="utf8")
    return summary
