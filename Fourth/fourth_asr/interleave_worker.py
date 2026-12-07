"""Render one independently reserved set of recordings into a timestamped WAV."""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random

from .interleave_audio import load_source, render_sample
from .interleave_plan import plan_blocks


_source_executors = {}


def _source_pool(workers):
    # Threads only read independent source headers and annotations. Each process
    # keeps its pool across jobs; bulk audio rendering stays on the calling thread.
    if workers not in _source_executors:
        _source_executors[workers] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="source-io")
    return _source_executors[workers]


def close_source_threads():
    """Join I/O threads before a serial caller starts another build or forks."""
    for executor in _source_executors.values():
        executor.shutdown(wait=True)
    _source_executors.clear()


def _load(item):
    language, offset, path, row = item
    try:
        return load_source(row, path, language), None
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, RuntimeError, OSError) as exc:
        return None, (offset, str(exc))


def run_render(picked, seed, max_seconds, wav, source_io_threads=1):
    """Return a rendered record or a retryable source/plan failure; output I/O errors propagate."""
    if source_io_threads < 1:
        raise ValueError("source_io_threads must be positive")
    if source_io_threads == 1:
        loaded = list(map(_load, picked))
    else:
        loaded = list(_source_pool(source_io_threads).map(_load, picked))
    invalid = [error for _, error in loaded if error is not None]
    if invalid:
        return {"invalid": invalid, "reason": invalid[0][1]}

    sources = [source for source, _ in loaded]
    rng = random.Random(seed)
    try:
        plan = plan_blocks(sources, rng, max_seconds=max_seconds)
        duration_ms = sum(max(unit.end_ms for unit in sources[i].units[a:b]) - sources[i].units[a].start_ms
                          for i, a, b in plan)
        # Allow for rounding at sample boundaries before spending the rest on gaps.
        budget = max(0, math.floor(max_seconds * 1000 - duration_ms - len(plan)))
        gaps = [0]
        for _ in plan[1:]:
            gap = min(budget, rng.randint(80, 400)) if rng.random() < 0.5 else 0
            gaps.append(gap)
            budget -= gap
        row = render_sample(sources, plan, gaps, wav)
    except ValueError as exc:
        return {"invalid": [], "reason": str(exc)}

    synthesis = row["synthesis"]
    clips = synthesis["clips"]
    seconds = clips[-1]["end_frame"] / synthesis["sample_rate"]
    if seconds > max_seconds:
        Path(wav).unlink()
        return {"invalid": [], "reason": f"拼接后音频超过 {max_seconds} 秒"}

    order = [picked[i][0] for i, _, _ in plan]
    switches = [f"{a}->{b}" for a, b in zip(order, order[1:]) if a != b]
    synthesis.update(scenario="semantic_interleave", languages=order, language_switches=len(switches))
    whole_offsets = []
    for i, source in enumerate(sources):
        used = [clip for clip in clips if clip["audio"] == str(source.path)]
        all_units = sum(b - a for k, a, b in plan if k == i) == len(source.units)
        whole = (all_units and used[0]["source_start_frame"] == 0
                 and used[-1]["source_end_frame"] == source.frames
                 and all(a["source_end_frame"] == b["source_start_frame"] for a, b in zip(used, used[1:])))
        for clip in used:
            clip["whole_source_used"] = whole
        if whole:
            whole_offsets.append(picked[i][1])
    return {"row": row, "whole_offsets": whole_offsets, "seconds": seconds, "switches": switches}
