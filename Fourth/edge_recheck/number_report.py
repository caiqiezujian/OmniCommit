"""Bounded, deterministic review samples and shareable statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import blake2b
from zipfile import ZIP_DEFLATED, ZipFile

import orjson

from .number_compare import ISSUES, STAGES
from .number_forms import FORM_LABELS
from .report import REASONS

FORMS = {**FORM_LABELS, "unclassified": "未识别具体数字形态"}
CAUSES = {**REASONS, "invalid_prefix": "去尾后正文、标签或时间区间无法核对"}
FLAGS = {
    "original_numeric": "原因为开头数字疑点或末尾数字不符",
    "number_diff": "按原规则重算的数字序列不同",
    "other_reason_diff": "原因为其他项，但也有数字序列差异",
    "surface_only": "仅检测到单位或韩泰数词等补充线索",
    "join_changed": "合并后标注数字序列有变化",
    "join_breaks_match": "合并后原本一致的数字变得不同",
    "partial_ref": "主窗口仅覆盖部分参考文本",
    "also_head": "主因在末尾，开头也未匹配",
    "itn_error": "归一化失败",
    "empty_tokens": "归一化后无有效内容",
}


def counts():
    return {key: Counter() for key in ("issues", "forms", "surface_forms", "flags", "reasons", "stages")}


def _update(group, case):
    group["issues"][case["issue"]] += 1
    group["reasons"][case["reason"]] += 1
    group["stages"][case["stage"]] += 1
    group["forms"].update(case["forms"])
    if "surface_only" in case["flags"]:
        group["surface_forms"].update(case["forms"])
    group["flags"].update(case["flags"])


class Audit:
    def __init__(self, info, examples):
        self.info = info
        self.limit = examples
        self.total = 0
        self.all = counts()
        self.languages = defaultdict(counts)
        self.form_issues = defaultdict(Counter)
        self.samples = defaultdict(dict)

    def add(self, case):
        self.total += 1
        lang = case["lang"]
        _update(self.all, case)
        _update(self.languages[lang], case)
        for form in case["forms"]:
            self.form_issues[form][case["issue"]] += 1
        # Keep a stable sample even when the input is sorted by source or language.
        n = case["line"]
        rank = (blake2b(str(n).encode(), digest_size=8).digest(), n)
        groups = [("issue", case["issue"]), *(("form", tag) for tag in case["forms"])]
        if "surface_only" in case["flags"]:
            groups.extend(("surface", tag) for tag in case["forms"])
        if "original_numeric" in case["flags"]:
            groups.append(("reason", case["reason"]))
        for key in groups:
            bucket = self.samples[(lang, *key)]
            if len(bucket) < self.limit or rank < max(bucket):
                bucket[rank] = case
                if len(bucket) > self.limit:
                    del bucket[max(bucket)]

    def results(self):
        if self.total != self.info["total"]:
            raise ValueError(f"统计数 {self.total:,} 与待复核数 {self.info['total']:,} 不符")
        examples = {}
        for (lang, axis, label), bucket in sorted(self.samples.items()):
            for rank, case in sorted(bucket.items()):
                item = examples.setdefault(case["line"], {**case, "selected_for": []})
                item["selected_for"].append(f"{axis}/{label}")
        summary = {
            "mode": self.info["mode"],
            "scope": self.info["scope"],
            "total": self.total,
            **self.all,
            "by_language": {
                lang: {"total": sum(group["issues"].values()), **group}
                for lang, group in sorted(
                    self.languages.items(), key=lambda item: -sum(item[1]["issues"].values())
                )
            },
            "form_issues": self.form_issues,
            "labels": {
                "issues": ISSUES,
                "forms": FORMS,
                "stages": STAGES,
                "flags": FLAGS,
                "reasons": {k: CAUSES.get(k, k) for k in self.all["reasons"]},
            },
            "max_examples_per_group": self.limit,
            "sample_rows": len(examples),
        }
        return summary, sorted(examples.values(), key=lambda e: (e["lang"], e["issue"], e["line"]))


def _pct(n, total):
    return f"{n / total:.2%}" if total else "—"


def describe(s):
    total, flags, issues = s["total"], s["flags"], s["issues"]
    lines = [
        "# 待复核录音的数字差异",
        "",
        f"范围为{s['scope']}，共 {total:,} 条，按原始行号计数。每条只选一个主窗口。",
        "开头数字疑点取首轮开头，其余优先取末尾复跑。复跑失败单列，不用首轮结果代替。语种取主窗口标注，缺失记为 und。",
        "",
        f"- 原判定涉及数字 {flags['original_numeric']:,} 条，含开头 {s['reasons']['head_number']:,} 条、末尾 {s['reasons']['numeric']:,} 条。",
        f"- 现有 ITN 下数字序列不同 {flags['number_diff']:,} 条，占全部待复核 {_pct(flags['number_diff'], total)}。其中 {flags['other_reason_diff']:,} 条原因为其他项。",
        f"- 按原空格拼回语义块再做 ITN，整个窗口归一化后一致 {issues['join_exact']:,} 条，另有 {issues['join_numbers']:,} 条仅数字序列一致。反向有 {flags['join_breaks_match']:,} 条原本数字一致、拼回后不一致。",
        f"- 另有 {flags['surface_only']:,} 条仅发现数字后单位或韩语、泰语数词变化。这些补充线索未计入数字序列不同。",
        "",
        "这些是文本对照线索。仅一侧提取到数字可能是另一侧的口语读法未被识别。窗口截断、语种冲突或实际漏字也可能造成差异。没有自动放行或过滤。",
        "",
        "## 按标注语种统计",
        "",
        "| 语种 | 待复核 | 原因涉及数字 | 数字序列不同 | 占该语种待复核 | 合并后窗口 ITN 一致 | 无法比较 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lang, group in s["by_language"].items():
        g, i = group["flags"], group["issues"]
        n = group["total"]
        lines.append(
            f"| {lang} | {n:,} | {g['original_numeric']:,} | {g['number_diff']:,} | "
            f"{_pct(g['number_diff'], n)} | {i['join_exact']:,} | {i['unavailable']:,} |"
        )
    lines += [
        "",
        "## 每条录音的主类型（互斥）",
        "",
        "按原流程逐块归一化后提取含数字的词，依序比较。原本不同且拼回后能对上的优先列入合并两类。其余类型均基于原规则。",
        "",
        "| 主类型 | 条数 | 占全部待复核 |",
        "|---|---:|---:|",
    ]
    for k, label in ISSUES.items():
        lines.append(f"| {label} | {issues[k]:,} | {_pct(issues[k], total)} |")
    lines += [
        "",
        "## 数字表达形式（可重叠）",
        "",
        "标记原因为数字、数字序列不同或有补充线索的可比窗口。形态来自整个主窗口，可能包括上下文中双方都写对的数字。各项不能相加。",
        "",
        "| 表达形式 | 涉及录音 | 其中合并后窗口 ITN 一致 | 其中仅补充线索 |",
        "|---|---:|---:|---:|",
    ]
    for k, n in s["forms"].most_common():
        lines.append(
            f"| {FORMS[k]} | {n:,} | {s['form_issues'][k]['join_exact']:,} | {s['surface_forms'][k]:,} |"
        )
    lines += [
        "",
        "## 每个语种的类型明细",
        "",
        "同一语种内按出现次数排序，仅列非零项。",
        "",
    ]
    for lang, group in s["by_language"].items():
        lines += [f"### {lang}（{group['total']:,} 条）", ""]
        for key, name, labels in [
            ("issues", "主类型", ISSUES),
            ("forms", "表达形式", FORMS),
            ("surface_forms", "其中仅补充线索", FORMS),
        ]:
            items = [f"{labels[k]} {n:,}" for k, n in group[key].most_common()]
            lines += [f"- **{name}**　" + ("、".join(items) or "无")]
        lines.append("")
    lines += ["## 原始待复核原因", ""]
    for k, n in s["reasons"].most_common():
        lines.append(f"- {CAUSES.get(k, k)}（{k}）　{n:,} 条")
    lines += ["", "## 额外检查（可重叠）", ""]
    for k, n in flags.most_common():
        lines.append(f"- {FLAGS[k]}　{n:,} 条")
    lines += [
        "",
        f"按语种分别为主类型、表达形式、补充线索和原判定数字原因每组抽最多 {s['max_examples_per_group']} 条。去重后 {s['sample_rows']:,} 条，见 examples.md 或 examples.jsonl。案例含原文和识别内容，分享前请检查敏感信息。",
    ]
    return "\n".join(lines) + "\n"


def _text(text):
    return " ".join(text.splitlines()) or "（无）"


def render_examples(examples):
    yield "# 原文与 ASR 对照\n\n每条录音只展示一次。★ 为统计主窗口。竖线分隔复跑原始语义块，数字序列中的 ∅ 表示未提取到数字。\n\n"
    for case in examples:
        yield f"## {case['lang']} · {ISSUES[case['issue']]} · 原始第 {case['line']} 行\n\n"
        forms = "、".join(FORMS[f] for f in case["forms"]) or "无"
        if "surface_only" in case["flags"]:
            forms += "（仅补充线索）"
        yield f"待复核原因　{CAUSES.get(case['reason'], case['reason'])}　　形态　{forms}\n\n"
        for stage, p in case["pairs"].items():
            mark = "★" if case["stage"] == stage else " "
            cut = "（参考文本可能超窗）" if p.get("partial_ref") else ""
            yield f"    {mark} {STAGES[stage]}  {p.get('lang') or 'und'} {cut}\n"
            yield f"      原文  {_text(' | '.join(p.get('blocks') or [p['ref']]))}\n"
            yield f"      ASR   {_text(p['asr'])}\n\n"
        if "numbers" in case:
            nums = case["numbers"]
            for k, title in (("by_block", "原规则"), ("joined", "合并后"), ("asr", "ASR   ")):
                yield f"    {title}  {' / '.join(nums[k]) or '∅'}\n"
            yield "\n"


def write_reports(folder, summary, examples):
    report = describe(summary)
    (folder / "report.md").write_text(report, encoding="utf8")
    (folder / "summary.json").write_bytes(
        orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
    )
    with (folder / "examples.md").open("w", encoding="utf8") as stream:
        stream.writelines(render_examples(examples))
    with (folder / "examples.jsonl").open("wb") as stream:
        for case in examples:
            stream.write(orjson.dumps(case, option=orjson.OPT_APPEND_NEWLINE))
    with ZipFile(folder / "share.zip", "w", compression=ZIP_DEFLATED) as bundle:
        for name in ("report.md", "summary.json", "examples.md", "examples.jsonl"):
            bundle.write(folder / name, name)
