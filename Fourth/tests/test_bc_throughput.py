"""Exercise per-GPU scheduling and exact checkpoint progress without CUDA."""
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import acoustic, run


def _plan(root, limit=None):
    counts = {"A": 1234, "B": 10, "C": 6}
    for grade in "BC":
        data = b"".join(run.dump({"id": f"{grade}{i}"}) for i in range(counts[grade]))
        (root / f"{grade}.jsonl").write_bytes(data.rstrip(b"\n"))
    sources, parts = run.index(root, 1, limit)
    return dict(parts=parts, partial=bool(limit), counts=counts, prepared=str(root),
                sources=sources, audio_root=str(root))


@pytest.mark.parametrize("limit, total", [(None, 16), (8, 14), (3, 6)])
def test_count_resume_with_final_unterminated_source_and_torn_checkpoint(tmp_path, limit, total):
    plan = _plan(tmp_path, limit)
    b, c = plan["parts"]
    checkpoint = tmp_path / (c["name"] + ".partial")
    checkpoint.write_bytes(b"{}\n{}\n{")
    assert run._workload(plan, tmp_path) == ([c, b], total, 2)
    (tmp_path / (b["name"] + ".jsonl")).touch()
    assert run._workload(plan, tmp_path) == ([c], total, min(10, limit or 10) + 2)


def test_dynamic_claim_unique_and_progress_ignores_restored_rate(monkeypatch):
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    tasks = list(range(500))
    with ThreadPoolExecutor(max_workers=8) as pool:
        portions = pool.map(lambda _: list(run._claim(tasks, counter)), range(8))
        assert sorted(n for group in portions for n in group) == tasks
    monkeypatch.setattr(run, "monotonic", lambda: 0.0)
    progress = run._Progress(ctx, 3650, 40)
    progress.record([{}] * 9 + [dict(issues=["text_mismatch"])])
    monkeypatch.setattr(run, "monotonic", lambda: 10.0)
    label = progress.label()
    assert "全卡进度 50/3,650" in label and "异常 1，1.00 行/s，预计剩余 1.00 小时" in label


def test_prefetch_only_one_batch_ahead_and_propagates_error():
    started = [Event() for _ in range(3)]

    def prepare(batch):
        started[batch].set()
        if batch == 2:
            raise ValueError("bad batch")
        return batch * 10

    with ThreadPoolExecutor(max_workers=1) as pool:
        batches = run._prefetched(range(3), prepare, pool)
        assert next(batches) == (0, 0)
        assert started[1].wait(5) and not started[2].is_set()
        assert next(batches) == (1, 10)
        with pytest.raises(ValueError, match="bad batch"):
            next(batches)


@pytest.mark.parametrize("readers", [0, 4])
def test_launch_buffered_resume_preserves_source_order(tmp_path, monkeypatch, capsys, readers):
    plan = _plan(tmp_path)
    work = tmp_path / "job"
    folder = work / "align"
    folder.mkdir(parents=True)
    checkpoint = folder / "C-0001.partial"
    first = (tmp_path / "C.jsonl").read_bytes().splitlines(keepends=True)[0]
    checkpoint.write_bytes(run.dump(dict(id="C0", source_sha256=run.sha(first))) + b'{"i')
    calls = []

    def prepare(rows, root, *, precut, executor):
        assert (executor is not None) == bool(readers)
        assert root == plan["audio_root"] and not precut
        return rows, list((executor.map if executor else map)(lambda row: row["id"], rows))

    def infer(rows, model, root, threshold, *, precut, prepared, global_mode):
        assert global_mode == "reference" and rows is prepared[0]
        assert prepared[1] == [row["id"] for row in rows]
        calls.append(prepared[1])
        return rows

    monkeypatch.setattr(acoustic, "Models", lambda args, device: object())
    monkeypatch.setattr(acoustic, "prepare_rows", prepare)
    monkeypatch.setattr(acoustic, "align_rows", infer)
    args = SimpleNamespace(command="align", work=work, gpus="cpu", prefetch_workers=readers,
                           batch_buffer=2, batch_size=2, similarity=.8, multilingual_global="reference")
    with patch.dict(os.environ):
        run.launch(args, plan)
        run.launch(args, plan)
    assert [len(batch) for batch in calls] == [4, 1, 4, 4, 2]
    assert calls[0][0] == "C1"
    for grade in "BC":
        source = (tmp_path / f"{grade}.jsonl").read_bytes().splitlines(keepends=True)
        rows = (folder / f"{grade}-0001.jsonl").read_bytes().splitlines()
        assert [json.loads(r) for r in rows] == [
            dict(json.loads(raw), source_sha256=run.sha(raw)) for raw in source]
    assert "全卡进度 16/16 行，复用 1，本次新增 15" in capsys.readouterr().out
