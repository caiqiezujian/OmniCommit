"""Read live, replaced and migrated checkpoints without importing vLLM."""
from collections import deque
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from bc_realign import resegment as pipe, resegment_eta as eta


def setup_work(work, legacy=False):
    (work / "answers").mkdir()
    (work / "inputs").mkdir()
    parts = []
    for i, entries in enumerate(([{"job": {}}, {"error": "错"}, {"job": {}}], [{"job": {}}])):
        data = b"".join(map(pipe.dump, entries))
        name = f"{i:06d}.jsonl"
        (work / "inputs" / name).write_bytes(data)
        parts.append(dict(name=name, count=len(entries), digest=pipe.sha(data)))
    info = dict(version=1, parts=parts, jobs=3, rows=4, invalid=1)
    config = dict(manifest=pipe.sha(pipe.dump(info)), code={} if legacy else pipe.code_id(), model="本地")
    (work / "manifest.json").write_bytes(pipe.dump(info))
    (work / "inference.json").write_bytes(pipe.dump(config))
    return parts, pipe.sha(pipe.dump(config))


def test_pending_recovered_final_and_partial(tmp_path, capsys):
    parts, sig = setup_work(tmp_path)
    (tmp_path / "answers/000001.tmp").write_bytes(b"half written")
    rows = [dict(cuts=[[3]], attempts=1, recovered=True), dict(error="错", source_error=True, attempts=0),
            dict(error="待重试", attempts=1, pending=True)]
    pipe.write_result(tmp_path, parts[0], sig, rows)
    tracker = eta.Progress(tmp_path)
    assert tracker.snapshot()[:3] == (1, 0, 1)
    assert tracker.snapshot()[:3] == (1, 0, 1)
    eta.monitor(tmp_path, 18.54, 0)
    line = capsys.readouterr().out
    assert "剩余 2" in line and "参考速度 18.54" in line
    rows[-1] = dict(error="需复核", attempts=2)
    pipe.write_result(tmp_path, parts[0], sig, rows)
    assert tracker.snapshot()[:3] == (1, 1, 0)
    pipe.write_result(tmp_path, parts[1], sig, [dict(cuts=[[1]], attempts=1)])
    assert tracker.snapshot()[:3] == (2, 1, 0)
    eta.monitor(tmp_path, None, 60)
    assert "已全部结算" in capsys.readouterr().out


def test_legacy_zero_attempts_and_stale(tmp_path, capsys):
    parts, sig = setup_work(tmp_path, legacy=True)
    pipe.write_result(tmp_path, parts[0], sig, [dict(error="输入超长", attempts=0),
                                              dict(error="原文错误", attempts=0),
                                              dict(cuts=[[3]], attempts=1)])
    path = tmp_path / "answers/000000.jsonl"
    os.utime(path, (1000000, 1000000))
    assert eta.Progress(tmp_path).snapshot()[:3] == (1, 1, 0)
    eta.monitor(tmp_path, 12, 0)
    assert "暂停估时" in capsys.readouterr().out
    path.write_bytes(path.read_bytes() + b"{}\n")
    with pytest.raises(ValueError, match="断点校验失败"):
        eta.Progress(tmp_path).snapshot()


def test_rate_uses_deltas_and_sliding_window():
    history = deque()
    assert eta.estimate(history, 0, 50000, 18.54)[0] == 18.54
    assert eta.estimate(history, 60, 53000, 18.54)[0] == 18.54
    assert eta.estimate(history, 600, 62000, 18.54)[0] == 20
    assert eta.estimate(history, 1860, 71000, 18.54)[0] == 10
    with pytest.raises(ValueError, match="完成数回退"):
        eta.estimate(history, 1920, 1, 18.54)
