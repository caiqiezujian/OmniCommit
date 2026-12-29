"""Independent blind ASR crops. Only potential boundary issues get displaced probes."""
from __future__ import annotations

from collections import Counter
import logging
import os

from bc_realign.batching import RATE, Stage, audio_batches
from .compare import diagnose


class Model:
    """One local model per GPU. Use Fourth's duration buckets and OOM splitting."""
    device = "cuda:0"

    def __init__(self, args, gpu):
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        import torch
        from qwen_asr import Qwen3ASRModel

        if not torch.cuda.is_available():
            raise RuntimeError(f"卡 {gpu} 不可用，请检查容器中的 CUDA")
        torch.cuda.set_device(0)
        self.torch = torch
        self.size = args.batch_size
        self.budget = args.audio_budget_seconds * RATE
        self.stats = Counter()
        self.stage = Stage("ASR", self)
        self.model = Qwen3ASRModel.from_pretrained(
            str(args.asr_model), local_files_only=True, device_map=self.device,
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            max_inference_batch_size=self.size, max_new_tokens=args.max_new_tokens,
        )
        # Repeated once per batch on the server. Keep all other warnings visible.
        logging.getLogger("transformers.generation.utils").addFilter(
            lambda record: not record.getMessage().startswith("Setting `pad_token_id` to `eos_token_id`"))

    def record(self, stage, count, audio_seconds, elapsed, outcome):
        self.stats[outcome] += 1
        if outcome == "ok":
            self.stats["maximum"] = max(count, self.stats["maximum"])

    def performance(self):
        peak = self.torch.cuda.max_memory_allocated() / 2**30
        return (f"累计峰值 {peak:.1f} GiB，最大批量 {self.stats['maximum']}，"
                f"OOM {self.stats['oom']} 次")

    def transcribe(self, wavs):
        def call(batch):
            # Do not inject the expected language, transcript or neighbouring text.
            predictions = self.model.transcribe(audio=[(x, RATE) for x in batch], language=None)
            return [(p.language or "", p.text or "") for p in predictions]

        return audio_batches(wavs, call, self.size, len, self.budget, stage=self.stage)


def load(job, audio_root, shift_ms):
    from .audio import read_pair

    e = job["event"]
    row = dict(line=job["line"], index=job["index"], audio=job["audio"],
               grade=e.get("grade"), original_line=e.get("original_line"), status=e.get("status"),
               cut_ms=e["end_ms"], period=e.get("period", False), keys=e.get("keys", []),
               cue=e.get("cue") or {}, clip_gap_ms=e.get("clip_gap_ms"),
               old_hint_gap_ms=e.get("old_hint_gap_ms"), clean_audio=job.get("clean_audio"),
               track="unavailable", left=job["left"], right=job["right"], clips=0)
    if job.get("error"):
        row.update(category="invalid_window", detail=job["error"])
    else:
        try:
            row.update(read_pair(job, audio_root, shift_ms=shift_ms))
        except (OSError, ValueError, OverflowError) as exc:
            row.update(category="audio_error", detail=str(exc)[:400])
    return row


def _recognize(model, pairs):
    sides = [side for pair in pairs for side in pair]
    if not sides:
        return
    answers = model.transcribe([s.pop("wav") for s in sides])
    if len(answers) != len(sides):
        raise RuntimeError("转录条数与输入音频片段数不一致")
    for side, result in zip(sides, answers):
        if isinstance(result, Exception):
            side.update(error=str(result)[:300])
        else:
            lang, text = result
            side.update(language=lang, text=text)


def evaluate(model, rows):
    available = [r for r in rows if "pairs" in r]
    _recognize(model, [r["pairs"]["0"] for r in available])
    probes = []
    for row in available:
        pairs = row.pop("pairs")
        left, right = pairs.pop("0")
        row.update(left=left, right=right, clips=2)
        if "error" in left or "error" in right:
            row.update(category="asr_error", detail=left.get("error") or right.get("error"))
            continue
        base = diagnose(left, right)
        row.update(base)
        if base["probe"] and pairs:
            probes.append((row, pairs))

    _recognize(model, [pair for _, pairs in probes for pair in pairs.values()])
    for row, pairs in probes:
        valid = {key: pair for key, pair in pairs.items() if all("error" not in s for s in pair)}
        if valid:
            row["initial_category"] = row["category"]
            row.update(diagnose(row["left"], row["right"], valid))
        row["clips"] += 2 * len(pairs)
        row["probe_errors"] = len(pairs) - len(valid)
        row["probe_asr"] = {
            key: [{k: v for k, v in s.items() if k in ("start_ms", "end_ms", "language", "text", "error")}
                  for s in pair] for key, pair in pairs.items()
        }
    return rows
