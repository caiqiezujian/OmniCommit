"""Stage only successful paired_speech alignments, keeping their local line numbers."""

from __future__ import annotations

import shutil
from tempfile import TemporaryFile

import orjson

from data_studio.sources import audio_name, load
from data_studio.triage_export import apply_decision
from fourth_asr.timestamped_source import parse_record, reference_text

FILES = ("align_summary.json", "pairs.jsonl", "timestamped.jsonl")
DIRECT_PASS = {
    "bucket": "usable",
    "action": "keep",
    "reason": "edge_asr_direct_pass",
    "explanation": "本批次按首尾 ASR 复核通过处理，整条保留。",
}


class PairedBatch:
    """Store the small batch's audio keys, never an index of the entire base corpus."""

    def __init__(self, root, stack, output):
        self.tag = "/".join(root.parts[-2:])
        self.paths = set()
        self.hashes = set()
        self.pending = stack.enter_context(TemporaryFile(dir=output))  # noqa: SIM115 - managed by ExitStack
        info = load(root / "align_summary.json")
        if (
            any(
                type(info[k]) is not int or info[k] < 0
                for k in ("passed", "review", "total", "phrases")
            )
            or not info["passed"]
            or info["passed"] + info["review"] != info["total"]
        ):
            raise ValueError(f"{root} 对齐统计不符或没有通过记录")

        # Both segment and align emit ordered subsets. Skip rejected pairs
        # without loading their transcripts into an in-memory dictionary.
        rows = phrases = 0
        with (
            (root / "pairs.jsonl").open("rb") as source,
            (root / "timestamped.jsonl").open("rb") as aligned,
        ):
            pairs = map(orjson.loads, source)
            for rows, raw in enumerate(aligned, 1):
                try:
                    row = orjson.loads(raw)
                    pair = next((p for p in pairs if p["id"] == row["id"]), None)
                    self._stage(pair, row, rows)
                except (KeyError, ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(
                        f"新批次 {self.tag} 时间戳第 {rows} 行无效，{exc}"
                    ) from exc
                phrases += len(row["timestamps"])
        if (rows, phrases) != (info["passed"], info["phrases"]):
            raise ValueError(
                f"新批次 {self.tag} 的通过录音数或短语数与 align_summary.json 不符"
            )
        self.summary = {
            "source_batch": self.tag,
            "input": str(root / "timestamped.jsonl"),
            "added": rows,
            "edge_policy": DIRECT_PASS["reason"],
            "align_review": info["review"],
        }
        print(
            f"[新批次] {self.tag} 首尾直接通过 {rows:,} 条，整条保留，追加到原三轮可用清单末尾",
            flush=True,
        )

    def _stage(self, pair, row, line):
        path = audio_name(row)
        digest = row["audio_sha256"]
        if (
            not pair
            or not digest
            or digest != pair["audio_sha256"]
            or path != pair["audio"]
            or reference_text(row) != "<zh><spk1>" + pair["text"]
        ):
            raise ValueError("音频、原文或顺序与 pairs.jsonl 不符")
        if any(
            k in row
            for k in ("edge_triage", "source_batch", "source_batch_line", "reason")
        ):
            raise ValueError("含旧批次、复核或去尾标记")
        aliases = {path, pair["source_audio"]}
        if digest in self.hashes or not self.paths.isdisjoint(aliases):
            raise ValueError(f"新批次内重复录音 {path}")
        parse_record(row, pair["duration_ms"], release_on="timed-span")
        self.paths.update(aliases)
        self.hashes.add(digest)
        row = apply_decision(row, DIRECT_PASS, line)
        row["edge_triage"].update(stage="paired_speech", trimmed=False)
        row.update(source_batch=self.tag, source_batch_line=line)
        self.pending.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))

    def check_base(self, path, row, line):
        if path in self.paths or row.get("audio_sha256") in self.hashes:
            raise ValueError(f"新批次 {self.tag} 与原始第 {line} 行录音重复，{path}")

    def append(self, target, totals):
        self.pending.seek(0)
        shutil.copyfileobj(self.pending, target, length=4 << 20)
        self.summary["first_line"] = totals["usable"] + 1
        totals["usable"] += self.summary["added"]
        self.summary["last_line"] = totals["usable"]
