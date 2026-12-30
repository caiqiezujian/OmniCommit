"""Use the B/C vLLM runner and phrase checks directly on untimed transcripts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from bc_realign import resegment as qwen
from bc_realign import resegment_prompt, resegment_text, text_screen
from bc_realign.run import dump, fingerprint, sha


def add_arguments(parser):
    parser.add_argument(
        "--prepare-only", action="store_true", help="只生成推理分片和实际提示词预览"
    )
    parser.add_argument(
        "--terms-file", type=Path, help="可选，UTF-8 术语表，每行一个原文中的完整词组"
    )
    parser.add_argument(
        "--model", type=Path, help="本地模型，默认 /data/yb/models/Qwen3.8-27B"
    )
    parser.add_argument(
        "--gpus", default="0,1", help="每组使用 TP 张卡，多组并行领取任务"
    )
    parser.add_argument("--tp", type=qwen.positive, help="默认每组两张 GPU")
    parser.add_argument(
        "--batch-size", type=qwen.positive, default=128, help="每组的并发上限"
    )
    parser.add_argument("--gpu-memory", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=qwen.positive, help="默认 8192")
    parser.add_argument(
        "--retries", type=int, help="首次推理失败后最多重试几次，默认 2"
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="继续处理切分失败的记录，已成功的不再推理",
    )


def _jobs(pairs, terms):
    seen = set()
    with pairs.open("rb") as source:
        for line, raw in enumerate(source, 1):
            row = json.loads(raw)
            key, text = row["id"], row["text"]
            if (
                not key
                or key in seen
                or not row["audio"]
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise ValueError(f"pairs.jsonl 第 {line} 行重复或缺少必要字段")
            seen.add(key)
            # A product name inside Chinese speech is not a speaker/language change.
            # Only include hints that actually occur in this recording.
            hints = {t for t in terms if t in text}
            hints.update(m[0] for m in text_screen.MODEL.finditer(text))
            job = {"blocks": [{"language": "zh", "text": text}], "terms": sorted(hints)}
            yield {"meta": {"merged_line": line, "source_sha256": sha(raw)}, "job": job}


def _prepare(pairs, work, terms_file):
    if not pairs.is_file():
        raise ValueError(f"缺少 {pairs}，请先用 collect --mode move 或 copy 正式整理")
    terms = set()
    if terms_file:
        terms = {
            t.strip()
            for t in terms_file.read_text(encoding="utf-8-sig").splitlines()
            if t.strip()
        }
    before = fingerprint(pairs)
    # Make the same input contract as resegment.infer, without manufacturing
    # timestamps, B/C grades, or placeholder audio windows.
    with TemporaryDirectory(dir=work.parent, prefix=".input-") as temp:
        stage = Path(temp) / "qwen"
        (stage / "inputs").mkdir(parents=True)
        parts, total = [], 0
        for (group,) in qwen.chunks(_jobs(pairs, terms), 128):
            if not parts:
                preview = resegment_prompt.messages(group[0]["job"])
                (stage / "prompt_preview.json").write_text(
                    json.dumps(preview, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            name = f"{len(parts):06d}.jsonl"
            payload = b"".join(map(dump, group))
            (stage / "inputs" / name).write_bytes(payload)
            parts.append({"name": name, "count": len(group), "digest": sha(payload)})
            total += len(group)
        if not total or before != fingerprint(pairs):
            raise ValueError("pairs.jsonl 为空或在准备时被修改")
        info = {
            "version": 1,
            "partial": False,
            "rows": total,
            "jobs": total,
            "invalid": 0,
            "has_index": False,
            "parts": parts,
        }
        (stage / "manifest.json").write_bytes(dump(info))
        if work.exists():
            if qwen.manifest(work) != info:
                raise ValueError(
                    "配对清单或实际术语与切分断点不一致，请核对 --terms-file 和 --work-dir"
                )
        else:
            stage.rename(work)
    print(
        f"[切分准备] {total:,} 条，{len(parts):,} 片，预览 {work / 'prompt_preview.json'}",
        flush=True,
    )


def _export(pairs, work):
    info = qwen.manifest(work)
    counts = Counter(total=0, passed=0, review=0, phrases=0)
    reasons = Counter()
    parent = work.parent
    success, review, report = (
        "segmented.jsonl",
        "segment_review.jsonl",
        "segment_summary.json",
    )
    with TemporaryDirectory(dir=parent, prefix=".segment-") as tmp:
        stage = Path(tmp)
        with (stage / success).open("wb") as dst, (stage / review).open("wb") as bad:
            for raw, entry, answer in qwen.finish_items(pairs, work, info):
                row = json.loads(raw)
                counts["total"] += 1
                if "error" in answer:
                    counts["review"] += 1
                    reasons[answer["error"]] += 1
                    bad.write(dump(dict(row, segmentation=answer)))
                    continue
                # The model can only choose offsets. The original text, including
                # whitespace, is authoritative for downstream alignment.
                mapping = {
                    "text": row["text"],
                    "blocks": [{"start": 0, "language": "zh", "speaker": "spk1"}],
                }
                result = resegment_text.project(entry["job"], mapping, answer["cuts"])
                segments = [item["text"] for item in result["segments"]]
                counts["passed"] += 1
                counts["phrases"] += len(segments)
                dst.write(dump(dict(row, segments=segments)))
        (stage / report).write_bytes(dump(dict(counts, errors=reasons.most_common(10))))
        for name in (review, report, success):
            (stage / name).replace(parent / name)
    print(
        f"[切分完成] 共 {counts['total']:,} 条，通过 {counts['passed']:,}，待复核 {counts['review']:,}，"
        f"短语 {counts['phrases']:,} 个。结果 {parent / success}，失败明细 {parent / review}",
        flush=True,
    )
    if not counts["passed"]:
        raise ValueError("本批没有可对齐记录，请检查切分失败明细")


def run(args):
    root = args.work_dir
    pairs, work = root / "pairs.jsonl", root / "qwen"
    if args.retry_failed and (root / "align_cache/plan.json").exists():
        raise ValueError("本目录已有对齐断点，请在单独工作目录处理切分失败的记录")
    _prepare(pairs, work, args.terms_file)
    if not args.prepare_only:
        args.work = work
        args.queue_size = 128
        qwen.infer(args)
        _export(pairs, work)
