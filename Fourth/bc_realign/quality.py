"""Read flushed alignment rows without blocking the GPUs. Never use unsealed rows for publication."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
from threading import Event, Thread

from bc_realign.run import dump, sha

GROUPS = {
    "B": "B", "C": "C", "monolingual": "单语", "multilingual": "多语",
    "overlap": "Overlap 目录命中", "suspected_overlap": "旧片段交叠线索",
    "short_switch": "换语种后旧标注 ≤1 秒", "brief_switch": "换语种后短文本",
}
DURATIONS = ("gt_2000ms", "gt_3000ms", "gt_5000ms")


def atomic(path, raw):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _switch_flags(units):
    flags = set()
    for i, (lang, group) in enumerate(groupby(units, key=lambda u: u["language"])):
        if not i:
            continue
        items = list(group)
        hints = [u.get("search_ms") for u in items]
        if all(hints) and max(x[1] for x in hints) - min(x[0] for x in hints) <= 1000:
            flags.add("short_switch")
        text = "".join(u["text"] for u in items)
        letters = sum(c.isalnum() for c in text)
        if 0 < letters <= 4 or (lang not in {"zh", "ja", "th", "ko"} and
                                0 < letters <= 12 and len(text.split()) <= 2):
            flags.add("brief_switch")
    return flags


def _example(job, ev, tags):
    units = job.get("units", [])
    data = {k: job[k] for k in ("merged_line", "original_line", "grade", "grade_line", "audio")}
    data.update(tags=sorted(tags), issues=ev["issues"], detail=ev.get("detail", ""),
                asr=ev.get("asr"), runs=ev.get("runs", []), switches=ev.get("switches", []))
    if "joint_check" in ev:
        data["joint_check"] = ev["joint_check"]
        data["first_attempt"] = ev.get("first_attempt", [])
    if "native_check" in ev:
        data["native_check"] = ev["native_check"]
    if "switch_check" in ev:
        data["switch_check"] = ev["switch_check"]
        if ev.get("retained_row"):
            units = []  # The 27B cuts do not belong to the original clock.
    data["phrases"] = []
    for i, unit in enumerate(units):
        phrase = dict(unit)
        if ev.get("words"):
            words = ev["words"][i]
            phrase["new_ms"] = [words[0]["start_ms"], words[-1]["end_ms"]]
        data["phrases"].append(phrase)
    return data


class Stats:
    def __init__(self, total, indexed):
        self.total, self.indexed = total, indexed
        self.counts = Counter(rows=0, passed=0, failed=0, not_aligned=0)
        self.issues = Counter()
        self.timing, self.rejected = Counter(), Counter()
        self.durations = Counter(phrases=0, gt_2000ms=0, gt_3000ms=0, gt_5000ms=0)
        self.groups, self.languages = defaultdict(Counter), defaultdict(Counter)
        self.examples = {}

    def add(self, job, ev):
        if job["merged_line"] != ev["merged_line"] or not isinstance(ev["issues"], list):
            raise ValueError("阶段报告发现原文和声学证据行号不符")
        tags = {job["grade"]}
        if "switch_check" in ev:
            from . import precut, switch_report
            switch_report.record(self.timing, ev, tags)
            job = dict(job, units=precut.resolved_units(job, ev))
        if job.get("overlap") or ev.get("switch_check", {}).get("overlap"):
            tags.add("overlap")
        if job.get("suspected_overlap"):
            tags.add("suspected_overlap")
        units = job.get("units", [])
        languages = set(ev["languages"]) if ev.get("retained_row") else {u["language"] for u in units}
        if len(languages) > 1:
            tags.add("multilingual")
            tags.update(_switch_flags(units))
        elif languages:
            tags.add("monolingual")
        failed = bool(ev["issues"])
        if job.get("issue") and not ev.get("retained_row"):
            if job["issue"] not in ev["issues"]:
                raise ValueError("切分异常行未正确分流")
            result = "not_aligned"
        elif failed:
            result = "failed"
        else:
            result = "passed"
            if ev.get("retained_row"):
                lengths = ev["old_lengths"]
            elif not units or len(ev.get("words", [])) != len(units):
                raise ValueError("通过的声学行缺少短语时间戳")
            else:
                lengths = [g[-1]["end_ms"] - g[0]["start_ms"] for g in ev["words"]]
            longest = 0
            for length in lengths:
                if length <= 0:
                    raise ValueError("阶段报告发现无效时间戳")
                longest = max(longest, length)
                self.durations["phrases"] += 1
                for key, threshold in zip(DURATIONS, (2000, 3000, 5000)):
                    self.durations[key] += length > threshold
            if longest > 2000:
                tags.add("long_phrase")
        self.issues.update(set(ev["issues"]))
        runs = ev.get("runs", [])
        if ev.get("granularity") == "phrase":
            self.timing["native_input_rows"] += 1
            clock = ev.get("native_check", {})
            if clock:
                self.timing["native_" + clock["route"] + "_rows"] += 1
                if any(r["backend"] == "ctc" for r in runs):
                    self.timing["ctc_rows"] += 1
                if not failed:
                    if not clock.get("valid"):
                        raise ValueError("原生时间结构无效，无法计入通过数")
                    for flag, present in native_flags(job, ev).items():
                        if present:
                            self.timing[flag] += 1
                            tags.add(flag)
                    self.timing["turn_edits"] += len(clock["turn_edits"])
        edits = [e for r in runs for e in r.get("timing", [])]
        check = ev.get("joint_check")
        if check is not None:
            self.timing["joint_rows"] += 1
            if check.get("error"):
                self.timing["joint_errors"] += 1
            if check.get("valid"):
                self.timing["native_valid_rows"] += 1
                if failed:
                    self.timing["native_only_rows"] += 1
            if check.get("changed_turns"):
                self.timing["native_changed_turn_rows"] += 1
            if check.get("max_move_ms", 0) > 160:
                self.timing["native_large_move_rows"] += 1
            if check.get("zero_words"):
                self.timing["native_zero_rows"] += 1
            if not failed:
                self.timing["joint_passed_rows"] += 1
                if not ev.get("first_attempt"):
                    self.timing["joint_direct_rows"] += 1
        for r in runs:
            if r.get("reason") == "switch_error":
                if r.get("detail", "").startswith("overlap "):
                    self.timing["overlap_runs"] += 1
                elif "touches the edge" in r.get("detail", ""):
                    self.timing["edge_runs"] += 1
                elif "outside the local search range" in r.get("detail", ""):
                    self.timing["joint_drift_runs"] += 1
            if r.get("unchanged_window"):
                self.timing["unchanged_runs"] += 1
            elif "uncapped_window_ms" in r:
                self.timing["guarded_runs"] += 1
        if ev.get("first_attempt"):
            self.timing["retried_rows"] += 1
            if not failed:
                self.timing["retry_passed_rows"] += 1
        if edits:
            self.timing["affected_rows"] += 1
            for e in edits:
                if e.get("rejected"):
                    self.rejected[e["rejected"]] += 1
                else:
                    self.timing["adjusted_phrases"] += 1
                    shared = e.get("shared_pairs", 0)
                    self.timing["joined_tokens"] += e["joined"] - shared
                    if shared:
                        self.timing["shared_pairs"] += shared
            if result == "passed":
                self.timing["adjusted_passed_rows"] += 1
        self.counts["rows"] += 1
        self.counts[result] += 1
        for key in tags:
            self.groups[key][result] += 1
        for lang in languages:
            self.languages[lang][result] += 1
        keys = ["error_" + issue for issue in ev["issues"]] if failed else ["passed"]
        if check is not None:
            if check.get("valid") and failed:
                keys.append("native_valid_but_rejected")
            if check.get("changed_turns"):
                keys.append("native_changed_commit")
            if check.get("error"):
                keys.append("joint_error")
        if edits and not failed:
            keys.append("timing_adjusted")
            if any(e.get("shared_pairs") for e in edits):
                keys.append("shared_interval_passed")
        if any("uncapped_window_ms" in r and not r.get("unchanged_window") for r in runs):
            keys.append("bounded_retry_" + result)
        keys.extend("timing_" + e["rejected"] for e in edits if e.get("rejected"))
        keys.extend(f"{k}_{result}" for k in tags if k not in ("B", "C"))
        for key in keys:
            if key not in self.examples:
                self.examples[key] = _example(job, ev, tags)

    def summary(self, complete=False):
        return dict(total=self.total, complete=complete, overlap_index=self.indexed, counts=self.counts,
                    groups=self.groups, languages=self.languages, issues=self.issues, durations=self.durations,
                    timing=self.timing, rejected_timing=self.rejected)

    def absorb(self, data):
        if data["overlap_index"] != self.indexed or not data["complete"]:
            raise ValueError("阶段报告不完整或使用了不同的 Overlap 索引")
        for key in ("counts", "issues", "durations"):
            getattr(self, key).update(data[key])
        self.timing.update(data.get("timing", {}))
        self.rejected.update(data.get("rejected_timing", {}))
        for key in ("groups", "languages"):
            for name, stats in data[key].items():
                getattr(self, key)[name].update(stats)


def _rate(n, total):
    return f"{n / total:.2%}" if total else "—"


def native_flags(job, ev):
    """Non-blocking review signals on rows with valid phrase intervals."""
    clock = ev["native_check"]
    flags = dict(zero_word=bool(clock["zero_words"]), large_move=clock["max_move_ms"] > 160,
                changed_turn=bool(clock["turn_edits"]), long_switch_gap=bool(clock.get("long_switch_gaps")),
                overlap_hint=bool(job.get("overlap") or job.get("suspected_overlap")),
                over_3s=any(g[-1]["end_ms"] - g[0]["start_ms"] > 3000 for g in ev.get("words", []))
                        or any(x > 3000 for x in ev.get("old_lengths", [])))
    if "switch_check" in ev:
        check = ev["switch_check"]
        flags["overlap_hint"] = bool(flags["overlap_hint"] or check.get("overlap"))
        flags.update(original_timing=check["outcome"] != "new", overlap_kept=bool(check.get("overlap_starts")),
                     weak_anchor=any(r["mode"] in ("sequential", "joint") for r in ev.get("runs", [])),
                     donor_missing=any("donor_unavailable" in p["notes"] for p in check.get("regions", [])))
    return flags


def native_report(t):
    extra = []
    if t.get("switch_rows"):
        from .switch_report import report
        extra = report(t)
    return extra + ["", "## 原生时间戳", "",
            f"整条输入 {t['native_whole_rows']:,} 行，分窗输入 {t['native_local_rows']:,} 行。"
            f"其中使用 CTC 的录音 {t['ctc_rows']:,} 行。未运行 ASR 复听。",
            "下列数字只统计时间结构通过的录音，各项可重叠，供后续复核。",
            f"- 短语内存在零时长字词 {t['zero_word']:,} 行，字词端点移动超过 160 ms {t['large_move']:,} 行。",
            f"- 校正后短语结束时间跨过 1 秒边界 {t['changed_turn']:,} 行，共 {t['turn_edits']:,} 个短语。",
            f"- 换人或换语种间隙超过 1 秒 {t['long_switch_gap']:,} 行，存在重叠线索 {t['overlap_hint']:,} 行。",
            f"- 存在超过 3 秒的短语 {t['over_3s']:,} 行。"]


def joint_report(t):
    if not t["joint_rows"]:
        return []
    return ["", "## 整条对齐与旧时间检查对照", "",
            f"整条对齐 {t['joint_rows']:,} 行，其中无法取得完整预测 {t['joint_errors']:,} 行。"
            f"无需重试即通过声学检查 {t['joint_direct_rows']:,} 行，含局部重试共通过 {t['joint_passed_rows']:,} 行。",
            f"用同一次整条预测模拟旧 TTS 的时间检查，通过 {t['native_valid_rows']:,} 行，"
            f"其中 {t['native_only_rows']:,} 行未通过最终声学检查。",
            f"原生校正后存在零时长字词 {t['native_zero_rows']:,} 行，端点移动超过 160 ms "
            f"{t['native_large_move_rows']:,} 行，短语结束时间跨 1 秒提交轮 {t['native_changed_turn_rows']:,} 行。",
            "旧规则只检查时间结构，不检查语种归属、局部 ASR 和间隙。这里仅做对照，原生校正不直接写入训练集。"]


def markdown(stats, name, complete):
    c, d = stats.counts, stats.durations
    checked = c["passed"] + c["failed"]
    label = {"first": "首批", "rest": "四卡补跑批", "all": "两批合计", "pilot": "同批试跑"}[name]
    native = bool(stats.timing["native_input_rows"])
    metric = "时间结构" if native else "声学"
    note = "只检查短语时间结构，导出时还要核对正文与原始标签。" if native else "声学通过仍需重建和 SFT 筛选。"
    lines = [f"# {label}{metric}质量{'汇总' if complete else '进度'}", "",
             f"已读取 {c['rows']:,}/{stats.total:,} 行。切分或源数据异常 {c['not_aligned']:,} 行，"
             f"进入{metric}检查 {checked:,} 行，通过 {c['passed']:,} 行，失败 {c['failed']:,} 行，"
             f"{metric}通过率 {_rate(c['passed'], checked)}，全体已读行通过率 {_rate(c['passed'], c['rows'])}。",
             "", note + "每条多语录音计入所涉及的每种语言，分组之间可能重叠。"
             "阶段数据按实际写盘顺序累计，不能视为全量随机抽样。", "",
             f"| 分组 | {metric}检查 | 通过 | 失败 | 通过率 | 切分或源异常 |",
             "|---|---:|---:|---:|---:|---:|"]
    group_rows = [(title, stats.groups.get(key, Counter())) for key, title in GROUPS.items()]
    language_rows = [("语种 " + key, stats.languages[key]) for key in sorted(stats.languages)]
    for title, counts in group_rows + language_rows:
        if title == GROUPS["overlap"] and not stats.indexed:
            lines.append("| Overlap 目录命中 | 未提供索引 | — | — | — | — |")
            continue
        n = counts["passed"] + counts["failed"]
        lines.append(f"| {title} | {n:,} | {counts['passed']:,} | {counts['failed']:,} "
                     f"| {_rate(counts['passed'], n)} | {counts['not_aligned']:,} |")
    phrasing = ("输出片段，含复用的原始时间" if stats.timing.get("switch_rows")
                else "新短语，区间来自首末字词的对齐时间")
    lines.extend(["", "旧片段交叠只依据拼接区间或不同说话人的旧时间戳。换语种后按连续同语种段统计，"
                  "短文本指最多 4 个字母或数字字符，非中日韩泰另含最多 2 个词且不超过 12 个字符的片段。",
                  "", "## 输出片段时长" if stats.timing.get("switch_rows") else "## 新短语时长", "",
                  f"仅统计{metric}通过的 {d['phrases']:,} 个{phrasing}。"
                  f"其中 {stats.groups.get('long_phrase', {}).get('passed', 0):,} 条录音含超过 2 秒的短语。",
                  "", "| 阈值 | 超过阈值 | 占比 |", "|---|---:|---:|"])
    for sec, key in zip((2, 3, 5), DURATIONS):
        lines.append(f"| {sec} 秒 | {d[key]:,} | {_rate(d[key], d['phrases'])} |")
    lines.extend(["", "## 异常原因", "", "同一行可以有多个原因。", ""])
    lines.extend(f"- {k}  共 {n:,} 行" for k, n in stats.issues.most_common())
    t = stats.timing
    if native:
        lines.extend(native_report(t))
        return "\n".join(lines) + "\n"
    lines.extend(["", "## 短语时间校正", "",
                  f"重试 {t['retried_rows']:,} 行。按最后一次对齐结果统计，"
                  f"发现时间异常 {t['affected_rows']:,} 行，其中校正后通过全部声学检查 {t['adjusted_passed_rows']:,} 行。",
                  f"局部调整 {t['adjusted_phrases']:,} 个短语，合入相邻词的零时长字词 {t['joined_tokens']:,} 个。"
                  f"同短语共享观测区间 {t['shared_pairs']:,} 对。短语数含整行最终未通过的情况。",
                  f"限制重试窗口 {t['guarded_runs']:,} 段，窗口未变化而免重试 {t['unchanged_runs']:,} 段。"
                  f"最终触边 {t['edge_runs']:,} 段，预测重叠 {t['overlap_runs']:,} 段，重叠两侧可能各记一次。",
                  "以下按每段遇到的首个无法修复的原因统计。", ""])
    lines.extend(f"- {k}  共 {n:,} 段" for k, n in stats.rejected.most_common())
    lines.extend(joint_report(t))
    return "\n".join(lines) + "\n"


def write(folder, stats, name, *, complete=False, milestone=False):
    folder.mkdir(parents=True, exist_ok=True)
    raw = dump(stats.summary(complete))
    text = markdown(stats, name, complete).encode("utf-8")
    if milestone:
        prefix = f"{stats.counts['rows']:09d}"
        # A resumed run may encounter already completed shards in a different
        # order. Preserve the actual snapshots of the original run.
        if not (folder / (prefix + ".json")).exists():
            atomic(folder / (prefix + ".md"), text)
            atomic(folder / (prefix + ".json"), raw)
    if stats.examples:
        atomic(folder / "examples.jsonl", b"".join(dump(dict(category=k, **v)) for k, v in stats.examples.items()))
    atomic(folder / "latest.md", text)
    atomic(folder / "latest.json", raw)
    metric = "时间结构" if stats.timing["native_input_rows"] else "声学"
    print(f"[质量 {name}] 已读 {stats.counts['rows']:,}/{stats.total:,} 行，{metric}通过 {stats.counts['passed']:,}，"
          f"异常 {stats.counts['failed']:,}，切分或源异常 {stats.counts['not_aligned']:,}，{folder / 'latest.md'}",
          flush=True)


class Monitor:
    """Watch atomic shard renames and incomplete final writes. Rebuild counters on resume."""

    def __init__(self, work, plan, index, folder, interval):
        self.work, self.plan, self.folder, self.interval = work, plan, folder, interval
        self.stats = Stats(index["rows"], index["overlap_index"])
        self.positions = {}
        self.sealed = set()
        self.stop, self.error = Event(), None

    def poll(self, *, final=False):
        for part in self.plan["parts"]:
            name = part["name"]
            if name in self.sealed:
                continue
            done = self.work / "align" / (name + ".jsonl")
            sealed = done.is_file()
            path = done if sealed else done.with_suffix(".partial")
            if not sealed and final:
                raise ValueError(f"声学分片尚未完成 {name}")
            try:
                stream = path.open("rb")
            except FileNotFoundError:
                if final:
                    raise
                continue  # Not started, or atomically renamed while polling.
            src = Path(self.plan["phrases"]) / (part["grade"] + ".jsonl")
            with stream, src.open("rb") as source:
                offset, point = self.positions.get(name, (0, part["start"]))
                stream.seek(offset)
                source.seek(point)
                while raw := stream.readline():
                    if not raw.endswith(b"\n"):
                        if sealed:
                            raise ValueError(f"声学分片尾行截断 {name}")
                        break
                    original = source.readline()
                    evidence = json.loads(raw)
                    if not original or source.tell() > part["end"] or evidence["source_sha256"] != sha(original):
                        raise ValueError(f"阶段统计遇到声学断点错位 {name}")
                    self.stats.add(json.loads(original), evidence)
                    self.positions[name] = stream.tell(), source.tell()
                    n = self.stats.counts["rows"]
                    if n == min(1000, self.interval) or n % self.interval == 0:
                        write(self.folder, self.stats, self.work.name, milestone=True)
                if sealed:
                    if source.tell() != part["end"]:
                        raise ValueError(f"声学分片缺少记录 {name}")
                    self.sealed.add(name)
        if final and self.stats.counts["rows"] != self.stats.total:
            raise ValueError("阶段报告与应有总行数不符")

    def _watch(self):
        try:
            while not self.stop.wait(5):
                self.poll()
        except Exception as exc:
            self.error = exc
            print(f"[质量异常] {exc}。保留声学任务，汇总前将终止检查。", flush=True)

    def run(self, launch):
        # A small first preview, then snapshots at exact row milestones.
        thread = Thread(target=self._watch, daemon=True)
        thread.start()
        try:
            launch()
        finally:
            self.stop.set()
            thread.join()
        if self.error:
            raise self.error
        self.poll(final=True)
        write(self.folder, self.stats, self.work.name, complete=True)
        return self.stats.summary(True)
