"""Keep availability, genuinely new times and downstream action changes distinct."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import precut, records, run, switch_source
from fourth_asr.timestamped_source import parse_record


def record(t, ev, tags):
    check = ev["switch_check"]
    outcome = check["outcome"]
    if (outcome == "pending") != bool(ev["issues"]) or (outcome == "original") != bool(ev.get("retained_row")):
        raise ValueError("分语种结果与异常状态不一致")
    t["switch_rows"] += 1
    t["switch_" + outcome] += 1
    tags.add("switch_" + outcome)
    if check.get("source_issue"):
        t["switch_source_issues"] += 1
        t["switch_source_recovered"] += int(outcome == "original")
    for p in check.get("regions", []):
        for key in p["notes"]:
            t["note_" + key] += 1
        for a in p["attempts"]:
            if "reason" in a:
                t["attempt_" + a["reason"]] += 1
    for mode in {r["mode"] for r in ev.get("runs", [])}:
        t["mode_" + mode] += 1
    for r in ev.get("runs", []):
        t["phrases_" + r["origin"]] += r["unit_count"]
    t["phrases_original_row"] += len(ev.get("old_lengths", []))


def report(t):
    return ["", "## 分语种对齐与回退", "",
            "下面五类互斥。新时间仅表示模型返回了完整、可用的短语区间，未对真实语音内容做复听。", "",
            "| 处理结果 | 录音数 |", "|---|---:|",
            f"| 全部重新对齐 | {t['switch_new']:,} |",
            f"| 局部复用旧标注 | {t['switch_partial']:,} |",
            f"| 全部沿用旧区间，按合法父段或子段重建 | {t['switch_recovered_cuts']:,} |",
            f"| 整条保留原标注 | {t['switch_original']:,} |",
            f"| 待复核 | {t['switch_pending']:,} |", "",
            f"切分或源数据异常 {t['switch_source_issues']:,} 行，其中原标注校验可用 {t['switch_source_recovered']:,} 行。",
            f"新 Qwen 短语 {t['phrases_qwen_new']:,} 个，新 MMS 短语 {t['phrases_ctc_new']:,} 个。"
            f"局部或重建使用旧 span {t['phrases_original_span']:,} 个、旧父段 {t['phrases_original_segment']:,} 个。"
            f"整条保留的原片段另有 {t['phrases_original_row']:,} 个。", "",
            f"按实际采用的结果计行，可重叠。原分轨 {t['mode_donor']:,}，拼接帧 {t['mode_clip']:,}，"
            f"标注扩窗 {t['mode_hint']:,}，收窄重试 {t['mode_bounded']:,}，顺序补位 {t['mode_sequential']:,}，"
            f"整条补救 {t['mode_joint']:,}。分窗后保留交叠 {t['overlap_kept']:,} 行。",
            f"分轨不可用 {t['note_donor_unavailable']:,} 段，普通窗口预测交叠 {t['note_predicted_conflict']:,} 处。"
            "原始对齐失败次数含已经救回的窗口，详见 latest.json 的 timing.attempt_*。"]


def _actions(row, root):
    import recast_1s
    opts = SimpleNamespace(tail_policy="short-open", continuation_gap_ms=300, number_format="normalized")
    train, stats, _ = recast_1s.recast_record(row, root, opts)
    replies = train["messages"][2:2+2*len(train["audios"]):2]
    return [msg["content"] == recast_1s.WAIT for msg in replies], stats["switch_deferred_turns"]


def _edges(row, duration):
    """Compare only the same labelled text offsets. Never pair phrases by ordinal after a recut."""
    parts = parse_record(records.normalize_source_record(row), duration, release_on="timed-span")
    starts, ends = {}, {}
    pos, previous = 0, None
    for part in parts:
        for i, (lang, _, text) in enumerate(part.spans):
            if not i and previous is not None and lang != previous:
                starts[pos, lang] = int(part.start_ms // 1000) + 1
            pos += len("".join(text.split()))
            previous = lang
        ends[pos] = -(-part.end_ms // 1000)
    return starts, ends


class Pilot:
    def __init__(self, plan):
        self.originals = switch_source.Originals(plan)
        self.root = Path(plan["audio_root"])
        self.stats = Counter()
        self.changes = []

    def add(self, job, ev):
        if ev["issues"]:
            return
        old, = self.originals.rows([job])
        try:
            new = old if ev.get("retained_row") else precut.rebuild(old, job, ev)
            after, held_after = _actions(new, self.root)
        except (OSError, RuntimeError, *switch_source.BAD_SOURCE) as exc:
            self.stats["new_unreadable"] += 1
            self._sample(job, error=str(exc)[:300])
            return
        self.stats["new_readable"] += 1
        try:
            before, held_before = _actions(old, self.root)
        except (OSError, RuntimeError, *switch_source.BAD_SOURCE):
            self.stats["old_unreadable"] += 1
            return
        s = self.stats
        s["paired_rows"] += 1
        s["original_pairs"] += int(bool(ev.get("retained_row")))
        s["old_switch_holds"] += held_before
        s["new_switch_holds"] += held_after
        s["common_turns"] += min(len(before), len(after))
        s["extra_old_turns"] += max(0, len(before)-len(after))
        s["extra_new_turns"] += max(0, len(after)-len(before))
        edits = [(i, "WAIT" if a else "DIRECT", "WAIT" if b else "DIRECT")
                 for i, (a, b) in enumerate(zip(before, after), 1) if a != b]
        s["changed_rows"] += int(bool(edits))
        for _, a, b in edits:
            s[a + "_to_" + b] += 1
        if edits:
            self._sample(job, outcome=ev["switch_check"]["outcome"], actions=edits)
        try:
            source = _edges(old, ev["recording_ms"])
            target = _edges(new, ev["recording_ms"])
        except switch_source.BAD_SOURCE:
            s["edges_unavailable"] += 1
            return
        for key, left, right in zip(("onsets", "ends"), source, target):
            common = left.keys() & right.keys()
            s["common_" + key] += len(common)
            s["moved_" + key] += sum(left[k] != right[k] for k in common)

    def _sample(self, job, **data):
        if len(self.changes) < 128:
            self.changes.append(run.dump(dict(merged_line=job["merged_line"], audio=job["audio"], **data)))

    def lines(self):
        s = self.stats
        return ["", "## 对同一干声做 1 秒重铸", "",
                "对照为切分前的 B/C 原标注。两侧运行 recast_1s 的 short-open、300 ms 接续和默认等待策略。"
                "只比较共同音频轮，录音尾长变化单列。没有写入训练集。",
                f"新结果可重铸 {s['new_readable']:,} 行，重铸异常 {s['new_unreadable']:,} 行。"
                f"新旧均可重铸 {s['paired_rows']:,} 行（含原样保留 {s['original_pairs']:,} 行），"
                f"仅原标注无法重铸 {s['old_unreadable']:,} 行。",
                f"共同 {s['common_turns']:,} 轮，动作变化涉及 {s['changed_rows']:,} 行。"
                f"WAIT → DIRECT {s['WAIT_to_DIRECT']:,} 轮，DIRECT → WAIT {s['DIRECT_to_WAIT']:,} 轮。"
                f"仅原标注有 {s['extra_old_turns']:,} 轮，仅新结果有 {s['extra_new_turns']:,} 轮。",
                f"换语种主动等待由 {s['old_switch_holds']:,} 次变为 {s['new_switch_holds']:,} 次。"
                f"相同正文位置换语种起点跨秒 {s['moved_onsets']:,}/{s['common_onsets']:,} 处，"
                f"同一正文结尾跨秒 {s['moved_ends']:,}/{s['common_ends']:,} 处。",
                "action_changes.jsonl 提供动作改变或新重铸异常的样例。跨秒和动作改变只表示标签差异。"]
