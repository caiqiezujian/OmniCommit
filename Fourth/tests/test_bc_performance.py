"""Interval metrics on CPU and lightweight CUDA stand-ins."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign.performance import Performance


def test_split_retries_charge_failed_time_without_double_counting_audio():
    torch = Mock()
    metrics = Performance("cpu", torch)
    metrics.record("ASR", 9, 30.0, 0.25, "oom")
    metrics.record("ASR", 4, 12.5, 1.25, "ok")
    metrics.record("ASR", 5, 17.5, 1.50, "ok")
    metrics.record("Aligner", 7, 42, 0.5, "error")
    metrics.record("CTC", 1, 0.04, 0.02, "ok")
    line = metrics.label()
    assert len(line.splitlines()) == 1
    assert "ASR 成功 2 批，批量均值/最大 4.5/5，音频 30.00s，总耗时 3.00s，OOM 1 次，其他错误 0 次" in line
    assert "Aligner 成功 0 批，批量均值/最大 0.0/0，音频 0.00s，总耗时 0.50s，OOM 0 次，其他错误 1 次" in line
    assert "CTC 成功 1 批，批量均值/最大 1.0/1，音频 0.04s，总耗时 0.02s" in line
    assert "CPU 模式" in line
    assert metrics.label().count("成功 0 批，批量均值/最大 0.0/0，音频 0.00s，总耗时 0.00s，OOM 0 次，其他错误 0 次") == 3
    assert not torch.mock_calls


def test_cuda_peak_is_process_wide_and_only_sampled_during_reporting():
    cuda = Mock()
    cuda.max_memory_allocated.side_effect = [3 << 29, 1 << 30, 2 << 30, RuntimeError("unavailable")]
    metrics = Performance("cuda:0", SimpleNamespace(cuda=cuda))
    metrics.record("CTC", 1, 1, 0.1, "oom")
    assert not cuda.mock_calls
    assert "1.50 GiB" in metrics.label()
    metrics.record("ASR", 32, 32, 0.5, "ok")
    second = metrics.label()
    assert "1.50 GiB" in second and "ASR 成功 1 批" in second and "OOM 1 次" not in second
    assert "2.00 GiB" in metrics.label()
    assert "2.00 GiB" in metrics.label()
    assert cuda.mock_calls == [call.max_memory_allocated("cuda:0")] * 4


@pytest.mark.parametrize("torch", [None, SimpleNamespace(), SimpleNamespace(cuda=SimpleNamespace())])
def test_unavailable_cuda_counter_does_not_hide_counts(torch):
    metrics = Performance("cuda:0", torch)
    metrics.record("Aligner", 8, 80, 2.5, "ok")
    line = metrics.label()
    assert "Aligner 成功 1 批" in line and "峰值 不可用" in line
