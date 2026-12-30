"""Publish paired text-review evidence and timestamp subsets in original line order."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from contextlib import ExitStack
from hashlib import blake2b
from pathlib import Path

import orjson

from .number_compare import STAGES
from .qwen_prompt import LABELS
from .rejudge_policy import LABELS as PRIOR_LABELS
from .rejudge_report import ACTIONS, _counts, _pct, _sample, _table, _validate

EXAMPLES = 2


def _check_stamp(row, stamp):
    meta = stamp.get("edge_triage") or {}
    if meta.get("source_line") != row["line"] or any(
        meta.get(k) != row[k] for k in ("action", "reason")
    ):
        raise ValueError(f"第 {row['line']} 行判定和时间戳清单错位")
    if row["action"] == "trim_tail":
        trim = row["trim"]
        if (
            any(meta.get(k) != trim[k] for k in ("keep_blocks", "keep_audio_ms"))
            or len(stamp.get("timestamps") or []) != trim["keep_blocks"]
            or max(t.get("end_ms", -1) for t in stamp["timestamps"])
            != trim["keep_audio_ms"][1]
        ):
            raise ValueError(f"第 {row['line']} 行去尾副本与建议区间不一致")


def _render(case):
    q = case["qwen"]
    yield f"## {ACTIONS[case['action']]} · {case['lang']} · 原始第 {case['line']} 行\n\n"
    yield f"{case['previous_reason']} → {q['previous_reason']} → {case['reason']}　{case['explanation']}\n\n"
    for stage, pair in case["pairs"].items():
        result = q.get("verdict", {}).get(stage)
        label = LABELS[result["label"]] if result else "无模型判定"
        yield f"    {STAGES[stage]}  {label}\n"
        ref = " | ".join(pair.get("blocks") or [pair["ref"]])
        for name, text in (("原文", ref), ("ASR ", pair["asr"])):
            yield f"    {name}  {' '.join(text.splitlines()) or '（无）'}\n"
        if result:
            for ref, heard in result["pairs"]:
                yield f"    摘引  {orjson.dumps([ref, heard]).decode()}\n"
        yield "\n"
    for key, name in (
        ("blocked", "未送模原因"),
        ("error", "失败原因"),
        ("raw", "返回内容"),
    ):
        if key in q:
            yield f"    {name}  {orjson.dumps(q[key]).decode()}\n\n"
    if "trim" in case:
        trim = case["trim"]
        yield f"建议保留前 {trim['keep_blocks']} 块，训练区间 [0, {trim['keep_audio_ms'][1]} ms)。\n\n"


def _describe(s):
    total, usable, counts = s["total"], s["suggested_usable"], s["counts"]
    scope = "试跑子集" if s["pilot"] else "本轮待复核清单"
    lines = [
        "# Qwen 首尾文本复核",
        "",
        (
            f"{scope}共 {total:,} 条。有效回答 {s['valid_verdicts']:,} 条，未送模 {s['blocked']:,} 条，"
            f"模型复核失败 {s['errors']:,} 条。对应模型请求 {s['requests']:,} 次，含重试。"
        ),
        "仅比较已有 ASR 和标注文本，未重新识别或复听音频。以下建议未经人工验证，未修改原清单、音频或训练数据。",
        f"建议可用 {usable:,} 条（{_pct(usable, total)}），含去尾后可用。去尾后标注跨度至少 {s['min_keep_ms']:,} ms。",
        "",
        "| 建议 | 录音数 | 占本轮 |",
        "|---|---:|---:|",
        *(
            f"| {name} | {counts[k]:,} | {_pct(counts[k], total)} |"
            for k, name in ACTIONS.items()
        ),
        "",
        *_table("按主窗口标注语种", s["by_language"], {}),
        *_table("上一轮规则原因与本轮去向", s["by_previous_reason"], PRIOR_LABELS),
        *_table("本轮建议依据", s["by_reason"], s["reason_labels"]),
        *_table("模型标签与录音去向", s["by_label"], LABELS),
        "同一录音在同一标签下只计一次。不同窗口可能给出不同标签，各标签录音数不能相加。",
        (
            "所有已检窗口均判为写法一致、数字等价或轻微差异时直接保留。冲突或不确定留待复核。缺字另核对位置和去尾边界。"
            if s.get("policy") == "qwen"
            else "模型判定数字等价的窗口仍需通过后续规则检查。"
        ),
        "",
        "| 模型标签 | 首轮开头 | 首轮末尾 | 末尾复跑 |",
        "|---|---:|---:|---:|",
    ]
    for label, name in LABELS.items():
        values = " | ".join(
            f"{s['windows_by_label'][stage][label]:,}" for stage in STAGES
        )
        lines.append(f"| {name} | {values} |")
    lines.extend(
        [
            "",
            f"examples.md 与 examples.jsonl 按建议、语种、原因各抽最多 {EXAMPLES} 条，共 {s['sample_rows']:,} 条。",
            "根目录四份 JSONL 保留判定和证据，timestamps/ 下为逐行对应的本批时间戳副本。",
            "trim_tail 副本只保留完整前缀，使用音频时须遵守 edge_triage.keep_audio_ms。",
        ]
    )
    return "\n".join(lines) + "\n"


def publish(folder: Path, rows: Iterable[tuple[dict, dict]], info: dict) -> dict:
    """The caller owns the empty staging directory and publishes it atomically."""
    stamps = folder / "timestamps"
    stamps.mkdir()
    counts, status = _counts(), Counter()
    languages, prior, reasons, labels = (defaultdict(_counts) for _ in range(4))
    windows = {k: Counter(dict.fromkeys(LABELS, 0)) for k in STAGES}
    explanations, samples = {}, defaultdict(dict)
    previous = requests = 0
    with ExitStack() as stack:
        streams = {
            k: [
                stack.enter_context((path / f"{k}.jsonl").open("xb"))
                for path in (folder, stamps)
            ]
            for k in ACTIONS
        }
        for row, stamp in rows:
            _validate(row, previous, info["min_keep_ms"])
            _check_stamp(row, stamp)
            n = previous = row["line"]
            action, reason, lang, q = (
                row["action"],
                row["reason"],
                row["rejudge"]["lang"],
                row["qwen"],
            )
            keys = [k for k in ("blocked", "error", "verdict") if k in q]
            if len(keys) != 1 or (keys[0] != "verdict" and action != "review"):
                raise ValueError(f"第 {n} 行模型状态与判定不一致")
            status[keys[0]] += 1
            requests += q.get("attempts", 0)
            if "verdict" in q:
                verdict = q["verdict"]
                if not verdict or any(
                    stage not in windows
                    or not row.get(stage)
                    or result["label"] not in LABELS
                    for stage, result in verdict.items()
                ):
                    raise ValueError(f"第 {n} 行模型窗口或标签无效")
                for stage, result in verdict.items():
                    windows[stage][result["label"]] += 1
                for label in sorted({result["label"] for result in verdict.values()}):
                    labels[label][action] += 1
            counts[action] += 1
            languages[lang][action] += 1
            prior[q["previous_reason"]][action] += 1
            reasons[reason][action] += 1
            explanations[reason] = row["explanation"]
            for stream, value in zip(streams[action], (row, stamp)):
                stream.write(orjson.dumps(value, option=orjson.OPT_APPEND_NEWLINE))
            group = samples[action, lang, reason]
            rank = (blake2b(str(n).encode(), digest_size=8).digest(), n)
            if len(group) < EXAMPLES or rank < max(group):
                group[rank] = dict(_sample(row), qwen=q)
                if len(group) > EXAMPLES:
                    del group[max(group)]
    if sum(counts.values()) != info["total"]:
        raise ValueError(
            f"复核共 {sum(counts.values()):,} 条，应有 {info['total']:,} 条"
        )

    with (
        (folder / "examples.jsonl").open("xb") as data,
        (folder / "examples.md").open("x", encoding="utf8") as md,
    ):
        md.write(
            "# 首尾窗口对照\n\n竖线分隔语义块。摘引依次为原文与 ASR。分享前请检查样例中的敏感信息。\n\n"
        )
        for key in sorted(samples):
            for _, case in sorted(samples[key].items()):
                data.write(orjson.dumps(case, option=orjson.OPT_APPEND_NEWLINE))
                md.writelines(_render(case))
    summary = {
        **info,
        "counts": counts,
        "suggested_usable": counts["keep"] + counts["trim_tail"],
        "requests": requests,
        "valid_verdicts": status["verdict"],
        "blocked": status["blocked"],
        "errors": status["error"],
        "by_language": languages,
        "by_previous_reason": prior,
        "by_reason": reasons,
        "reason_labels": explanations,
        "by_label": labels,
        "windows_by_label": windows,
        "examples_per_group": EXAMPLES,
        "sample_rows": sum(map(len, samples.values())),
    }
    (folder / "summary.json").write_bytes(
        orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
    )
    (folder / "report.md").write_text(_describe(summary), encoding="utf8")
    return summary
