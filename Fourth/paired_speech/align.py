"""Align complete, untimed Chinese recordings without ASR or invented time hints."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from collections import Counter
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory


def add_arguments(parser):
    parser.add_argument(
        "--align-model",
        type=Path,
        default=Path("/data/yb/models/Qwen3-ForcedAligner-0.6B"),
    )
    parser.add_argument(
        "--gpus", default="0", help="一张或多张独立对齐卡，例如 0,1,2,3"
    )
    parser.add_argument("--batch-size", type=int, default=128, help="每卡每批录音上限")
    parser.add_argument(
        "--audio-budget-seconds",
        type=int,
        default=1920,
        help="每卡按填充后计算的音频秒数",
    )


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inputs(path):
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for i, line in enumerate(source, 1):
            row = json.loads(line)
            uid, parts = row["id"], row["segments"]
            if not isinstance(uid, str) or not uid or uid in seen:
                raise ValueError(f"切分清单第 {i} 行 id 为空或重复")
            seen.add(uid)
            if (
                not isinstance(parts, list)
                or not parts
                or not all(isinstance(p, str) and p.strip() for p in parts)
                or "".join(parts) != row["text"]
                or "<" in row["text"]
                or ">" in row["text"]
            ):
                raise ValueError(f"切分清单第 {i} 行短语与原文不符或包含保留标签")
            wav = Path(row["audio"])
            if not wav.is_absolute() or _digest(wav) != row["audio_sha256"]:
                raise ValueError(f"切分清单第 {i} 行 WAV 路径或内容与整理时不符，{wav}")
            yield row


def _timestamp(row, duration, prediction):
    from bc_realign import native_align, precut

    # Only one speaker, even when an English product name occurs. The native
    # parser groups its word clock back into exactly the input semantic cuts.
    units = [
        {"text": p, "language": "zh", "speaker": "spk1", "block": 0}
        for p in row["segments"]
    ]
    clock = {"zero_words": 0, "max_move_ms": 0, "turn_edits": []}
    ev = {
        "duration_ms": duration,
        "native_check": clock,
        "words": [None] * len(units),
        "runs": [{"backend": "qwen", "unit_count": len(units)}],
    }
    native_align._assign(ev, units, 0, 0, duration, prediction, True)
    native_align._complete(ev, units)
    source = {
        "id": row["id"],
        "audios": [row["audio"]],
        "audio_sha256": row["audio_sha256"],
        "messages": [
            {"role": "user", "content": "<audio>"},
            {"role": "assistant", "content": "<zh><spk1>" + row["text"]},
        ],
        "output": "",
    }
    if "source_text_path" in row:
        source["source_text_path"] = row["source_text_path"]
    return precut.rebuild(source, {"units": units}, ev)


def _batch(rows, model):
    from bc_realign import acoustic

    out = [None] * len(rows)
    requests, indices = [], []
    for i, row in enumerate(rows):
        try:
            wav, _, frames, rate = acoustic.read_audio(row, ".", with_clock=True)
        except (ValueError, OSError, RuntimeError) as exc:
            out[i] = dict(row, reason="audio_error", detail=str(exc))
            continue
        phrases = [(p, acoustic.QWEN["zh"]) for p in row["segments"]]
        requests.append((wav, phrases, frames * 1000 // rate))
        indices.append(i)
    predictions = model.align_joint(requests) if requests else []
    if len(predictions) != len(indices):
        raise RuntimeError("对齐模型返回条数与请求数不一致，未保存本批")
    for i, request, prediction in zip(indices, requests, predictions):
        try:
            out[i] = _timestamp(rows[i], request[2], prediction)
        except (ValueError, IndexError, OverflowError) as exc:
            out[i] = dict(rows[i], reason="alignment_failed", detail=str(exc))
    return out


def _worker(gpu, options, batches):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=gpu,
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    from bc_realign import acoustic
    from bc_realign.run import dump

    model = acoustic.Models(options, "cuda:0")
    for i, (path, batch) in enumerate(batches, 1):
        aligned = _batch(batch, model)
        partial = path.with_suffix(".partial")
        partial.write_bytes(dump(aligned))
        partial.replace(path)
        passed = sum("timestamps" in row for row in aligned)
        print(
            f"[对齐 GPU {gpu}] 本卡 {i}/{len(batches)} 批，本批通过 {passed}/{len(batch)} 条",
            flush=True,
        )


def _launch(gpus, options, pending):
    ctx = mp.get_context("spawn")
    active = {}
    try:
        for i, gpu in enumerate(gpus[: len(pending)]):
            child = ctx.Process(
                target=_worker, args=(gpu, options, pending[i :: len(gpus)])
            )
            child.start()
            active[child.sentinel] = child
        while active:
            for key in wait(list(active)):
                child = active.pop(key)
                child.join()
                if child.exitcode:
                    raise RuntimeError(
                        f"对齐进程 {child.pid} 退出码 {child.exitcode}，保留已完成批次，可原命令续跑"
                    )
    finally:
        for child in active.values():
            if child.is_alive():
                child.terminate()
            child.join()


def _publish(root, batches):
    from bc_realign.run import dump, load

    passed = phrases = 0
    reasons = Counter()
    with TemporaryDirectory(dir=root) as temp:
        good, bad, summary = [
            Path(temp) / name
            for name in (
                "timestamped.jsonl",
                "align_review.jsonl",
                "align_summary.json",
            )
        ]
        with good.open("wb") as ok, bad.open("wb") as review:
            for path, batch in batches:
                output = load(path)
                if [r["id"] for r in output] != [r["id"] for r in batch]:
                    raise ValueError(f"对齐断点与输入不一致，{path}")
                for row, source in zip(output, batch):
                    if "reason" in row:
                        audio, cuts = [row["audio"]], row["segments"]
                    else:
                        audio = row["audios"]
                        cuts = [item["text_plain"] for item in row["timestamps"]]
                    if (
                        audio != [source["audio"]]
                        or row["audio_sha256"] != source["audio_sha256"]
                        or cuts != source["segments"]
                    ):
                        raise ValueError(
                            f"对齐断点中的音频或切分已变化，{path}，{source['id']}"
                        )
                    if "reason" in row:
                        reasons[row["reason"]] += 1
                        review.write(dump(row))
                    else:
                        passed += 1
                        phrases += len(row["timestamps"])
                        ok.write(dump(row))
        rejected = sum(reasons.values())
        result = {
            "total": passed + rejected,
            "passed": passed,
            "review": rejected,
            "reasons": reasons,
            "phrases": phrases,
        }
        summary.write_bytes(dump(result))
        for p in (good, bad, summary):
            p.replace(root / p.name)
    print(
        f"[时间戳] 通过 {passed:,} 条，共 {phrases:,} 个短语，待复核 {rejected:,} 条，{root / good.name}"
    )
    return result


def run(args):
    from bc_realign import phrase_timing
    from bc_realign.resegment import exclusive
    from bc_realign.run import fingerprint, load, pin

    gpus = [s.strip() for s in args.gpus.split(",")]
    if not all(s.isascii() and s.isdecimal() for s in gpus) or len(
        set(map(int, gpus))
    ) != len(gpus):
        raise ValueError("--gpus 应为逗号分隔且不重复的卡号，例如 0,1")
    if args.batch_size < 1 or args.audio_budget_seconds < 1:
        raise ValueError("对齐批量和音频预算必须为正数")
    root, model = args.work_dir.resolve(), args.align_model.resolve()
    source = root / "segmented.jsonl"
    if not source.is_file():
        raise ValueError(f"缺少 {source}，请先用 segment 完成推理")
    cache = root / "align_cache"
    cache.mkdir(exist_ok=True)
    with exclusive(cache):
        plan = cache / "plan.json"
        if not plan.exists() and (
            any(cache.glob("*.json"))
            or any(
                (root / name).exists()
                for name in (
                    "timestamped.jsonl",
                    "align_review.jsonl",
                    "align_summary.json",
                )
            )
        ):
            raise ValueError("已有时间戳输出但缺少对应断点，请换新工作目录")
        identity = _digest(source)
        rows = list(_inputs(source))
        if not rows:
            raise ValueError("segmented.jsonl 中没有可对齐的语义切分")
        width = min(args.batch_size, (len(rows) + len(gpus) - 1) // len(gpus))
        if plan.exists():
            width = load(plan)["width"]
        pin(
            plan,
            {
                "version": 1,
                "segmented": identity,
                "width": width,
                "model": [
                    fingerprint(model / "config.json"),
                    *[fingerprint(p) for p in sorted(model.glob("*.safetensors"))],
                ],
            },
        )
        batches = [
            (cache / f"{i // width:06d}.json", rows[i : i + width])
            for i in range(0, len(rows), width)
        ]
        pending = [(p, batch) for p, batch in batches if not p.exists()]
        print(
            f"[对齐] 共 {len(rows):,} 条，复用 {len(batches) - len(pending)} 批，待处理 {len(pending)} 批",
            flush=True,
        )
        if pending:
            options = argparse.Namespace(
                align_model=model,
                alignment_policy=phrase_timing.NATIVE,
                ctc_model=None,
                batch_size=args.batch_size,
                audio_budget_seconds=args.audio_budget_seconds,
            )
            _launch(gpus, options, pending)
        if _digest(source) != identity:
            raise ValueError("对齐时切分清单发生变化，停止发布")
        result = _publish(root, batches)
        if not result["passed"]:
            raise ValueError("本批没有对齐成功的录音，请检查 align_review.jsonl")
        return result
