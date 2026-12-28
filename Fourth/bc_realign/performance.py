"""Per-process acoustic inference statistics, sampled when a progress line is printed."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _Stage:
    batches: int = 0
    items: int = 0
    largest: int = 0
    seconds: float = 0.0
    elapsed: float = 0.0
    oom: int = 0
    errors: int = 0

    def label(self):
        mean = self.items / self.batches if self.batches else 0.0
        return (f"成功 {self.batches} 批，批量均值/最大 {mean:.1f}/{self.largest}，"
                f"音频 {self.seconds:.2f}s，总耗时 {self.elapsed:.2f}s，"
                f"OOM {self.oom} 次，其他错误 {self.errors} 次")


class Performance:
    """Count successful batches once, charging all failed attempts to elapsed time."""

    def __init__(self, device, torch, *, asr=True):
        self.device = device
        self.torch = torch
        self._peak = None
        self._stages = {name: _Stage() for name in (("ASR", "Aligner", "CTC") if asr else ("Aligner", "CTC"))}

    def record(self, stage, count, audio_seconds, elapsed, outcome):
        stats = self._stages[stage]
        if outcome == "ok":
            stats.batches += 1
            stats.items += count
            stats.largest = max(stats.largest, count)
            stats.seconds += audio_seconds
        elif outcome == "oom":
            stats.oom += 1
        elif outcome == "error":
            stats.errors += 1
        else:
            raise ValueError(f"未知的推理结果 {outcome!r}")
        stats.elapsed += elapsed

    def _memory(self):
        if self.device == "cpu":
            return "CPU 模式"
        try:
            peak = self.torch.cuda.max_memory_allocated(self.device)
            self._peak = max(self._peak or 0, peak)
        except (AttributeError, RuntimeError, TypeError, AssertionError, ValueError):
            # Missing CUDA counters must not interrupt an otherwise valid alignment.
            pass
        peak = "不可用" if self._peak is None else f"{self._peak / (1 << 30):.2f} GiB"
        return f"进程显存分配峰值 {peak}"

    def label(self):
        """Consume this interval only. Never synchronize CUDA or reset its peak."""
        fields = [f"{name} {stats.label()}" for name, stats in self._stages.items()]
        self._stages = {name: _Stage() for name in self._stages}
        return " | ".join([*fields, self._memory()])
