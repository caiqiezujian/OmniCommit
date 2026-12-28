"""Exercise the real acoustic call sites with tiny, deterministic CUDA stand-ins."""
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock
import multiprocessing as mp
import sys
import weakref

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_switch_policy import LOCAL, PARTS, Models, finish, samples, source
from bc_realign import acoustic as ac, batching, run
from bc_realign.batching import BatchLimits, ExhaustedOOM, RATE, audio_batches


class CudaOOM(RuntimeError):
    pass


@pytest.fixture
def gpu(monkeypatch):
    torch = MagicMock()
    torch.cuda.OutOfMemoryError = CudaOOM
    torch.cuda.max_memory_allocated.return_value = 4 << 30
    qwen = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "qwen_asr", qwen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    monkeypatch.setattr(batching.gc, "collect", MagicMock())
    model = ac.Models(Obj(asr_model="a", align_model="f", ctc_model=None), "cuda:0")
    return model, torch, qwen


def test_explicit_limits_override_shared_and_batch_buffer_feeds_aligner():
    assert BatchLimits.from_args(Obj()) == BatchLimits(64, 128, 1920)
    assert BatchLimits.from_args(Obj(batch_size=8)) == BatchLimits(8, 8, 1920)
    limits = BatchLimits.from_args(Obj(batch_size=32, asr_batch_size=13, align_batch_size=99,
                                      audio_budget_seconds=1440))
    assert limits == BatchLimits(13, 99, 1440)
    assert limits.buffer(2) == 99
    assert limits.buffer(10) == 130


@pytest.mark.parametrize("option", ["--asr-batch-size", "--align-batch-size", "--audio-budget-seconds"])
def test_reject_invalid_cli_values(option):
    with pytest.raises(SystemExit):
        run.main(["align", "unused", "unused", "--asr-model", "x", "--align-model", "y", option, "0"])


@pytest.mark.parametrize("seconds,asr,align", [(15, 64, 128), (30, 64, 64), (60, 32, 32)])
def test_actual_batch_limits_apply_at_each_backend(gpu, seconds, asr, align):
    model, _, qwen = gpu
    assert qwen.Qwen3ASRModel.from_pretrained.call_args.kwargs["max_inference_batch_size"] == 64
    assert "max_inference_batch_size" not in qwen.Qwen3ForcedAligner.from_pretrained.call_args.kwargs
    model.asr.transcribe.side_effect = lambda audio, language: [Obj(language="en", text="yes")] * len(audio)
    model.fa.align.side_effect = lambda audio, **_: [Obj(items=[])] * len(audio)
    wavs = [np.zeros(seconds*RATE, np.float32)] * 128
    assert model.transcribe(wavs) == [("en", "yes")] * 128
    assert model.align([(w, "yes", "en") for w in wavs]) == [[]] * 128
    for fn, batch in [(model.asr.transcribe, asr), (model.fa.align, align)]:
        assert [len(c.kwargs["audio"]) for c in fn.call_args_list] == [batch] * (128//batch)


def test_oom_halves_only_affected_stage_and_duration_range(gpu, capsys):
    model, torch, _ = gpu
    calls = []
    captured = []

    def transcribe(audio, language):
        calls.append(len(audio))
        if len(audio) > 2 and len(audio[0][0]) > RATE:
            obj = np.empty(4)
            captured.append(weakref.ref(obj))
            raise CudaOOM("mock allocator exception")
        return [Obj(language="en", text=str(x[0])) for x, rate in audio]

    def cleanup():
        # No suspended exception traceback may retain the failed batch.
        assert captured[-1]() is None

    torch.cuda.empty_cache.side_effect = cleanup
    model.asr.transcribe.side_effect = transcribe
    wavs = [np.full(2*RATE, i) for i in range(8)]
    expected = [("en", str(i)) for i in range(8)]
    assert model.transcribe(wavs) == expected
    assert calls == [8, 4, 2, 2, 2, 2]
    assert model.transcribe(wavs) == expected
    assert calls[6:] == [2, 2, 2, 2]
    assert model.transcribe([w[:RATE] for w in wavs]) == expected
    assert calls[-1] == 8
    assert torch.cuda.empty_cache.call_count == 2
    assert not model.align_stage.caps and not model.ctc_stage.caps
    assert "[OOM GPU 6]" in capsys.readouterr().out
    label = model.metrics.label()
    assert "音频 40.00s" in label and "OOM 2 次" in label and "4.00 GiB" in label


def test_singleton_retried_once_and_neighbors_preserved(gpu):
    model, torch, _ = gpu
    calls = []

    def faulty(rows):
        calls.append(rows)
        if 7 in rows:
            raise RuntimeError("CUDA out of memory. Tried to allocate ...")
        return [x*10 for x in rows]

    values = audio_batches([1, 7, 2, 5, 3], faulty, 4, lambda x: x*RATE, 16*RATE,
                           stage=model.align_stage)
    assert isinstance(values[1], ExhaustedOOM)
    assert [values[i] for i in (0, 2, 3, 4)] == [10, 20, 50, 30]
    assert calls.count([7]) == 2 and torch.cuda.empty_cache.call_count == 3
    assert all(len(rows) * max(rows) <= 16 for rows in calls)


def test_transient_singleton_and_retry_for_ctc(gpu):
    model, _, _ = gpu
    model.ctc = MagicMock()
    model.ctc.align.side_effect = [CudaOOM(), ["ok"], CudaOOM(), CudaOOM()]
    assert model.align([(np.ones(RATE), "ดี", "th")]) == [["ok"]]
    value, = model.align([(np.ones(RATE), "ดี", "th")])
    assert isinstance(value, ExhaustedOOM)
    assert model.ctc.align.call_count == 4


def test_noncuda_fatal_errors_propagate_and_bad_data_stays_isolated(gpu):
    model, torch, _ = gpu
    for error in [RuntimeError("CUDA error: device-side assert triggered"),
                  RuntimeError("CPU allocator out of memory"), MemoryError("host memory")]:
        model.asr.transcribe.side_effect = error
        with pytest.raises(type(error), match=str(error)):
            model.transcribe([np.ones(RATE)] * 2)
    model.asr.transcribe.side_effect = None
    model.asr.transcribe.return_value = []
    with pytest.raises(RuntimeError, match="wrong number"):
        model.transcribe([np.ones(RATE)])

    def invalid(part):
        if 1 in part:
            raise ValueError("bad input")
        return part

    result = audio_batches([0, 1, 2], invalid, 3, lambda _: RATE, stage=model.asr_stage)
    assert result[0] == 0 and result[2] == 2 and type(result[1]) is ValueError
    assert not model.asr_stage.caps
    torch.cuda.empty_cache.assert_not_called()


@pytest.mark.parametrize("stage", ["global", "local", "align", "probe", "reference"])
def test_exhausted_oom_keeps_row_and_never_fakes_missing_evidence(stage, samples):
    error = ExhaustedOOM("persistent CUDA OOM")
    row, job = source(PARTS[:1] if stage == "global" else PARTS)
    mode = "reference" if stage in ("reference", "global") else "skip"
    predictions = {"global": [[error]], "reference": [[error], LOCAL],
                   "local": [[LOCAL[0], error, LOCAL[2]]], "align": [[LOCAL[0], LOCAL[2]]],
                   "probe": [LOCAL, [error]]}
    model = Models(predictions[stage])
    if stage == "align":
        original = model.align

        def fail_middle(requests):
            results = original(requests)
            results[1] = error
            return results

        model.align = fail_middle
    if stage == "probe":
        samples[3060*16:3140*16] += np.tile([1., -1.], 80*8)
    ev, = ac.align_rows([job], model, ".", precut=True, global_mode=mode)
    status, output, _, review, _ = finish(row, job, ev)
    if stage == "reference":
        assert status["ok"] and ev["global_asr_issue"] == "oom"
    else:
        assert status["issues"] == ["oom"] and "oom" in run.ISSUES
        assert output == run.dump(row) and review and "words" not in ev


def test_all_gpu_source_speed_excludes_resumes_and_repeat_crops(monkeypatch):
    monkeypatch.setattr(run, "monotonic", lambda: 1.)
    progress = run._Progress(mp.get_context("spawn"), 100, 80)
    progress.record([{"duration_ms": 15000, "runs": [{}, {}]}, {"duration_ms": 5000},
                     {"issues": ["audio_error"]}])
    monkeypatch.setattr(run, "monotonic", lambda: 3.)
    line = progress.label()
    assert "10.00 秒/秒" in line and "1.50 行/s" in line and "83/100" in line
