"""Prepare one manifest per auxiliary source and recast records on the 1 s grid."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import build_full_sft
import merge_tts_terms
import orjson
import recast_1s
import recast_terms_1s

RECAST = SimpleNamespace(
    legacy=False,
    focused_prompt=True,
    language="zh",
    number_format="normalized",
    tail_policy="short-open",
    continuation_gap_ms=300,
    no_short_wait=False,
)


def _terms(path, target, batch, log, counts, replace):
    name = f"tts{batch}"
    key, full_text = ("术语", "句子") if batch == 1 else ("term", "text")
    seen = set()
    counts[name] = counts[f"{name}_filtered"] = 0
    with path.open("rb") as src, target.open("xb") as dst:
        for line, raw in enumerate(src, 1):
            try:
                row = orjson.loads(
                    raw.removeprefix(b"\xef\xbb\xbf") if line == 1 else raw
                )
                term = merge_tts_terms.term_key(row[key])
                if "_source_line" in row:
                    raise ValueError("已有保留字段 _source_line")
                text = row[full_text]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"缺少非空的 {full_text}")
                # Reject before building the replacement set. A term whose only
                # second-batch example was invalid must keep its first batch.
                if "<" in text or ">" in text:
                    issue = {
                        "source": name,
                        "source_line": line,
                        "term": term,
                        "reason": "reserved_angle_bracket",
                    }
                    log.write(orjson.dumps(issue, option=orjson.OPT_APPEND_NEWLINE))
                    counts[f"{name}_filtered"] += 1
                    continue
                seen.add(term)
                if term in replace:
                    counts["tts1_replaced"] += 1
                    continue
                if not isinstance(row.get("audio"), str) or not row["audio"].strip():
                    raise ValueError("缺少 audio")
                if not isinstance(row.get("timestamps"), list) or not row["timestamps"]:
                    raise ValueError("缺少非空 timestamps")
                row["_source_line"] = line
                dst.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
                counts[name] += 1
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path} 第 {line} 行，{exc}") from exc
        if not src.tell():
            raise ValueError(f"术语文件为空 {path}")
    return seen


def prepare_sources(
    first: Path, second: Path, residual: Path, output: Path, workers: int
) -> dict:
    """Prepare only retained terms. Their relative WAV paths still use the original roots."""
    counts = {"tts1_replaced": 0}
    with (output / "tts_filtered.jsonl").open("xb") as log:
        new = _terms(second, output / "tts2.jsonl", 2, log, counts, set())
        old = _terms(first, output / "tts1.jsonl", 1, log, counts, new)
    if not old and not new:
        raise ValueError("两批术语过滤后均为空")
    counts.update(
        first_only_terms=len(old - new),
        shared_terms=len(old & new),
        second_only_terms=len(new - old),
    )
    paths = build_full_sft.residual_paths(residual.resolve(strict=True))
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (output / "residual.jsonl").open("x", encoding="utf-8", newline="\n") as dst,
    ):
        dst.writelines(pool.map(build_full_sft.residual_header, paths))
    counts["residual"] = len(paths)
    return counts


def _record(row, root, args, *, sidecar, source, line):
    if source == "main":
        sidecar.update(source="main", source_line=line, timestamp_line=line)
        for key in ("edge_triage", "source_batch", "source_batch_line"):
            if key in row:
                sidecar[key] = row[key]
        try:
            return recast_1s.recast_record(row, root, args, sidecar=sidecar)
        except (OSError, ValueError) as exc:
            # Missing mounts must not turn thousands of good recordings into
            # permanent rejections when the shard is committed.
            if (
                isinstance(exc, OSError)
                or isinstance(exc.__cause__, OSError)
                or str(exc).startswith("cannot read audio metadata")
            ):
                raise RuntimeError(
                    f"主集第 {line} 行无法读取音频，请确认挂载后续跑，{exc}"
                ) from exc
            raise
    if source == "residual":
        sidecar.update(source="residual", source_line=line)
        return build_full_sft.residual_record(row, root, args, sidecar=sidecar)
    if source not in ("tts1", "tts2"):
        raise ValueError(f"未知来源 {source}")
    original = row["_source_line"]
    sidecar.update(source="terms", source_line=original, timestamp_line=original)
    if source == "tts2":
        return merge_tts_terms.new_record(row, root, args, sidecar=sidecar)
    sidecar.update(terms_batch=1, term=merge_tts_terms.term_key(row["术语"]))
    return recast_terms_1s.term_record(row, root, args, sidecar=sidecar)


def convert(
    source: str, raw: bytes, line: int, root: Path
) -> tuple[bytes | None, dict | None, str | None]:
    """Return the canonical train bytes, matching turn index, or a rejection reason."""
    payload, _, _, sidecar, error = recast_1s.process_line(
        raw, root, RECAST, convert=partial(_record, source=source, line=line)
    )
    if error and source in ("tts1", "tts2"):
        try:
            original = orjson.loads(raw)["_source_line"]
        except (ValueError, TypeError, KeyError):
            original = line
        error = f"原文件第 {original} 行，{error}"
    return payload, sidecar, error
