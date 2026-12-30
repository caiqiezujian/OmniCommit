"""Link final pending recordings to the saved first/second ASR evidence, by physical line."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from data_studio.sources import audio_name, discover, load
from data_studio.triage import ACTIONS, BUCKETS, TriageStore, _edges


def _summary(folder, keys):
    path = folder / "summary.json"
    if not path.is_file():
        raise ValueError(f"缺少汇总 {path}")
    try:
        s = load(path)
        total, counts = s["total"], s["counts"]
        if (
            type(total) is not int
            or total < 0
            or set(counts) != set(keys)
            or any(type(n) is not int or n < 0 for n in counts.values())
        ):
            raise ValueError
        size = sum(counts.values())
        if keys == ACTIONS:
            source = s["source"]
            if (
                size != s["candidates"]
                or total - size != s["untouched"]
                or size > total
                or not isinstance(source, list)
                or len(source) != 3
                or not isinstance(source[0], str)
            ):
                raise ValueError
        elif (
            size != total
            or not isinstance(s["input"], str)
            or type(s["trimmed"]) is not int
            or not 0 <= s["trimmed"] <= counts["usable"]
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"汇总数量或来源无效 {path}") from exc
    return s


def _evidence(report, summary, action):
    path = report / f"{action}.jsonl"
    if not path.is_file():
        raise ValueError(f"缺少首尾复核结果 {path}")
    try:
        for _, _, row in _edges(
            path, action, summary["total"], summary["counts"][action]
        ):
            row.setdefault("reason", action)
            yield row
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"复核证据无效，请核对 {path} 的行号、重复项和数量。{exc}"
        ) from exc


def _exported(path, total, include_export=False):
    previous = 0
    with path.open("rb", buffering=1 << 20) as f:
        for i, raw in enumerate(f, 1):
            try:
                row = orjson.loads(raw)
                meta = row["edge_triage"]
                n = meta["source_line"]
                if (
                    type(n) is not int
                    or not previous < n <= total
                    or meta["bucket"] != "review"
                    or meta["action"] != "review"
                    or not isinstance(meta["reason"], str)
                    or not isinstance(meta["explanation"], str)
                ):
                    raise ValueError
                data = dict(meta, audio=audio_name(row))
                if include_export:
                    data["_review_raw"] = raw
                yield n, data
                previous = n
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(
                    f"{path} 第 {i} 条待复核信息无效、行号重复或乱序"
                ) from exc


def _audio_root(audit):
    for identity in (
        audit / "zero_asr/inputs.json",
        audit / "edge_asr/edge_inputs.json",
    ):
        if identity.is_file():
            try:
                return Path(load(identity)["audio_root"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"缺少有效的音频根目录 {identity}") from exc
    return None


def _website(audit):
    # Only trim candidates require seeking to individual source offsets. Keep both
    # Studio indexes outside the user's results and remove them after streaming.
    root = audit.parent / "bc_parallel_switch"
    if not (root / "final/timestamped.jsonl").is_file():
        raise ValueError(
            f"未找到三类导出或 {root}/final/timestamped.jsonl，仅统计首尾报告请显式使用 --edge-only"
        )
    sources, _ = discover(root, audio_root=_audio_root(audit))
    if "final" not in sources:
        raise ValueError(f"无法打开网站的全量数据源 {root}/final/timestamped.jsonl")
    with TemporaryDirectory(prefix="review-itn-") as tmp:
        try:
            store = TriageStore(audit, sources["final"], tmp)
        except FileNotFoundError as exc:
            raise ValueError(
                f"网站三分类缺少 {exc.filename}，仅统计首尾报告请显式使用 --edge-only"
            ) from exc
        yield store.status["counts"]["review"]
        for n, data in store.decisions():
            if data["bucket"] == "review":
                yield n, data


def _join(audit, report, summary, refs, expected):
    seen = 0
    audio_root = None
    # Each list is sorted by original physical line, not by audio. Unselected
    # evidence can include legitimate 0 ms exclusions and successfully trimmed rows.
    with ExitStack() as stack:
        stack.enter_context(closing(refs))
        reviews = stack.enter_context(closing(_evidence(report, summary, "review")))
        current = next(reviews, None)
        trims = None
        for n, meta in refs:
            while current and current["line"] < n:
                current = next(reviews, None)
            action = "trim_tail" if meta["reason"] == "invalid_prefix" else "review"
            row = current
            if action == "trim_tail":
                if current and current["line"] == n:
                    raise ValueError(f"源第 {n} 行去尾失败记录和普通待复核记录重复")
                if trims is None:
                    trims = stack.enter_context(
                        closing(_evidence(report, summary, action))
                    )
                row = next((r for r in trims if r["line"] >= n), None)
            if not row or row["line"] != n:
                raise ValueError(f"源第 {n} 行在 {action}.jsonl 缺少对应的首尾复核证据")
            audio = row["audio"]
            if audio != meta["audio"]:
                # An export absolutizes relative paths. Do not use basename or suffix matching.
                audio_root = audio_root or _audio_root(audit)
                if not audio_root or str(audio_root / audio) != meta["audio"]:
                    raise ValueError(f"源第 {n} 行音频与首尾复核证据不匹配")
            if action == "trim_tail":
                row.pop("trim", None)
                row.update(
                    action="review",
                    reason=meta["reason"],
                    explanation=meta["explanation"],
                )
            elif (
                row["reason"] != meta["reason"]
                or row["explanation"] != meta["explanation"]
            ):
                raise ValueError(f"源第 {n} 行待复核原因与首尾报告不匹配")
            if "_review_raw" in meta:
                row["_review_raw"] = meta["_review_raw"]
            seen += 1
            yield row
        if seen != expected:
            raise ValueError(
                f"待复核清单与汇总数量不符，读到 {seen:,} 条，应为 {expected:,} 条"
            )
        # Exhaust the iterators to check trailing duplicates and count mismatches.
        for stream in (reviews, trims or ()):
            for _ in stream:
                pass


def open_reviews(
    audit_dir: Path, triage_dir: Path | None = None, *, edge_only: bool = False, include_export: bool = False
) -> tuple[dict, Iterator[dict]]:
    """Prefer the published review set. Never silently broaden it to all edge cases."""
    audit = Path(audit_dir).resolve()
    report = audit / "edge_recheck/report"
    s = _summary(report, ACTIONS)
    info = {"source": s["source"][0], "report_dir": str(report), "triage_dir": None}
    if edge_only:
        info.update(
            mode="edge_only",
            total=s["counts"]["review"],
            scope="仅首尾二次报告，未合并 0 ms 排除和去尾前缀复核",
        )
        return info, _evidence(report, s, "review")
    triage = Path(triage_dir).resolve() if triage_dir else audit.parent / "triage"
    path = triage / "review.jsonl"
    if path.exists() or (triage / "summary.json").exists():
        if not path.is_file():
            raise ValueError(f"三类导出不完整，缺少 {path}")
        t = _summary(triage, BUCKETS)
        if (
            t["input"] != s["source"][0]
            or t["total"] != s["total"]
            or t["trimmed"] > s["counts"]["trim_tail"]
            or t["counts"]["review"]
            > s["counts"]["review"] + s["counts"]["trim_tail"] - t["trimmed"]
        ):
            raise ValueError("三类导出与首尾复核报告的来源或数量不匹配")
        refs = _exported(path, s["total"], include_export)
        info.update(
            mode="triage",
            total=t["counts"]["review"],
            scope="三类导出的最终待复核清单",
            triage_dir=str(triage),
        )
    else:
        refs = _website(audit)
        info.update(
            mode="website",
            total=next(refs),
            scope="按网站三分类规则合并首尾与 0 ms 报告后的待复核录音",
        )
    return info, _join(audit, report, s, refs, info["total"])
