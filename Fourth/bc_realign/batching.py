"""Bound padded audio per call. Recover CUDA OOM without changing source order."""
from __future__ import annotations

from dataclasses import dataclass
import gc
import os
from time import monotonic


RATE = 16000
DEFAULT_BUDGET = 1920


@dataclass(frozen=True)
class BatchLimits:
    asr: int
    align: int
    seconds: int

    @classmethod
    def from_args(cls, args):
        # Old invocations used a shared --batch-size. An explicit stage wins.
        shared = getattr(args, "batch_size", None)
        return cls(getattr(args, "asr_batch_size", None) or shared or 64,
                   getattr(args, "align_batch_size", None) or shared or 128,
                   getattr(args, "audio_budget_seconds", DEFAULT_BUDGET))

    def buffer(self, factor):
        return max(self.asr * factor, self.align)


class ExhaustedOOM(ValueError):
    """One isolated clip failed a second time after allocator cleanup."""


class Stage:
    """Local to one model and one GPU. Never store exception objects or tensors."""

    def __init__(self, name, metrics):
        self.name = name
        self.metrics = metrics
        self.caps = {}
        self.device = os.environ.get("CUDA_VISIBLE_DEVICES", metrics.device)

    @staticmethod
    def bucket(length):
        # Upper end of the duration range, in seconds: 1, 2, 4, 8, ...
        return 1 << (max(0, length-1) // RATE).bit_length()

    def limit(self, length, default):
        return min(default, self.caps.get(self.bucket(length), default))

    def is_cuda_oom(self, exc):
        if self.metrics.device == "cpu":
            return False
        error_type = getattr(self.metrics.torch.cuda, "OutOfMemoryError", None)
        if isinstance(error_type, type) and isinstance(exc, error_type):
            return True
        message = str(exc).lower()
        return "cuda out of memory" in message or "cuda error: out of memory" in message

    def recover(self, length, count, retried):
        gc.collect()
        self.metrics.torch.cuda.empty_cache()
        if count > 1:
            bucket = self.bucket(length)
            cap = self.limit(length, count // 2)
            self.caps[bucket] = cap
            action = f"{count} → {cap}，本卡 {bucket}s 档降至 {cap} 条"
        else:
            action = "单条重试仍失败，记录 oom" if retried else "清理缓存后单条重试一次"
        print(f"[OOM GPU {self.device}] {self.name} 最长 {length/RATE:.3f}s，{action}", flush=True)


def audio_batches(items, fn, size, samples, budget=DEFAULT_BUDGET * RATE, *, stage=None):
    """Group by duration and scatter results. Only the failed part is retried."""
    if not items:
        return []
    lengths = [samples(item) for item in items]
    order = list(range(len(items)))
    if len(items) > size or len(items) * max(lengths) > budget:
        order.sort(key=lengths.__getitem__, reverse=True)
    out = [None] * len(items)

    # The retry stack holds indices only. Avoid a recursive closure retaining
    # the full CPU audio buffers until the next cyclic garbage collection.
    pending = []
    start = 0
    while pending or start < len(order):
        if pending:
            ids, retried = pending.pop()
        else:
            # An indivisible recording over budget always runs alone.
            width = max(1, min(size, budget // max(1, lengths[order[start]])))
            ids, retried = order[start:start+width], False
            start += len(ids)
        width = len(ids)
        longest = max(lengths[i] for i in ids)
        limit = stage.limit(longest, width) if stage else width
        if width > limit:
            pending.extend((ids[pos:pos+limit], False) for pos in reversed(range(0, width, limit)))
            continue

        # Leave the except block BEFORE recovery. A traceback can retain the
        # entire failed forward pass and prevent empty_cache from helping.
        outcome, message = "ok", ""
        started = monotonic()
        try:
            values = fn([items[i] for i in ids])
            if len(values) != width:
                raise RuntimeError("model returned the wrong number of results")
        except (IndexError, ValueError, OverflowError) as exc:
            outcome, message = "error", str(exc)
        except RuntimeError as exc:
            if not stage or not stage.is_cuda_oom(exc):
                raise
            outcome = "oom"
        if stage:
            stage.metrics.record(stage.name, width, sum(lengths[i] for i in ids) / RATE,
                                 monotonic() - started, outcome)
        if outcome == "ok":
            for i, item in zip(ids, values):
                out[i] = item
            continue
        if outcome == "oom":
            stage.recover(longest, width, retried)
            if width == 1:
                if retried:
                    out[ids[0]] = ExhaustedOOM(f"{stage.name} CUDA OOM on isolated clip after retry")
                else:
                    pending.append((ids, True))
                continue
        elif width == 1:
            out[ids[0]] = ValueError(message)
            continue
        mid = width // 2
        pending.extend(((ids[mid:], False), (ids[:mid], False)))
    return out
