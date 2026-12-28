"""Switches from precut text to final screening, using deterministic model doubles."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_acoustic import precut_job, recording, span, word
from bc_realign import acoustic as ac, run, screen_sft


PARTS = [("我们开始吧。", 100, 1750, "zh", "spk1"), ("잠시만요.", 2100, 2900, "ko", "spk2"),
         ("要等多久？", 3420, 4850, "zh", "spk1")]
FULL = ("Chinese", "我们开始吧잠시만요要等多久")
LOCAL = [("Chinese", "我们开始吧"), ("Korean", "잠시만요"), ("Chinese", "要等多久")]


class Models:
    def __init__(self, predictions, parts=PARTS):
        self.predictions = iter(predictions)
        self.bounds = {t: (a, b) for t, a, b, *_ in parts}
        self.recognized, self.aligned = [], []

    @staticmethod
    def clip(w):
        return int(w[0]) // 16, (int(w[-1])+1) // 16

    def transcribe(self, wavs):
        self.recognized.append([self.clip(w) for w in wavs])
        return next(self.predictions)

    def align(self, requests):
        self.aligned.append([(lang, *self.clip(w)) for w, _, lang in requests])
        out = []
        for w, text, _ in requests:
            offset = self.clip(w)[0]
            a, b = self.bounds[text]
            out.append([word(text, a-offset, b-offset)])
        return out


@pytest.fixture
def samples(monkeypatch):
    # Recording indices give exact request boundaries. A linear ramp has zero
    # energy after detrending, unless the test adds activity to a gap.
    audio = np.arange(5000*16, dtype=np.float32)
    monkeypatch.setattr(ac, "read_audio", lambda *_: (audio, 5000))
    return audio


def source(parts=PARTS):
    row = recording(*(span(*p) for p in parts))
    row["duration_ms"] = row["timestamps"][0]["end_ms"] = 5000
    job = precut_job(row, [[len(t)] for t, *_ in parts])
    job.update(grade="B", grade_line=1, source_sha256=run.sha(run.dump(row)))
    return row, job


def finish(row, job, ev):
    raw = run.dump(job)
    audit = run.dump(dict(ev, source_sha256=run.sha(raw)))
    return run.finish_batch([("B", 1, run.dump(row), audit, raw, True)])[0]


@pytest.mark.parametrize("hyp", [("Chinese", "我们开始吧请等一下要等多久"), ValueError("bad transcript"),
                                 ("Chinese", "我们开始吧잠시만要等多久"), None])
def test_multi_global_cannot_exclude_in_either_pass(samples, hyp):
    row, job = source()
    model = Models([[hyp], LOCAL] if hyp else [LOCAL])
    mode = "reference" if hyp else "skip"
    ev, = ac.align_rows([job], model, ".", precut=True, global_mode=mode)
    assert ev["global_role"] == mode
    assert ("asr" in ev) == bool(hyp)
    assert len(model.recognized) == 1 + int(bool(hyp))
    assert not ev["issues"] and len(ev["words"]) == 3
    assert [c["probe_ms"] for c in ev["switches"]] == [[1750, 2100], [2900, 3420]]
    status, out, audit, _, _ = finish(row, job, ev)
    assert status["ok"] and status["switches"] == 2 and status["probes"] == 0
    assert screen_sft.assess("B", 1, out, audit, True, 2000) == (["ko", "zh"], None)
    assert "잠시만요.".encode() in out and "请等一下".encode() not in out
    ev["switches"].pop()
    assert finish(row, job, ev)[0]["issues"] == ["invalid_output"]


def test_single_language_remains_required_in_mixed_batch(samples):
    _, multi = source()
    _, mono = source(PARTS[:1])
    model = Models([[("Chinese", "我们开始吧")], LOCAL])
    a, b = ac.align_rows([multi, mono], model, ".", precut=True, global_mode="skip")
    assert a["global_role"] == "skip" and b["global_role"] == "required"
    assert not a["issues"] and not b["issues"]
    assert model.recognized[0] == [(0, 5000)]
    parts = [PARTS[0], (*PARTS[2][:4], "spk2")]
    model = Models([[("Chinese", "错")], [LOCAL[0], LOCAL[2]]])
    ev, = ac.align_rows([source(parts)[1]], model, ".", precut=True, global_mode="skip")
    assert ev["issues"] == ["text_mismatch"] and "words" not in ev
    assert not model.aligned


@pytest.mark.parametrize("side", ["start", "end"])
@pytest.mark.parametrize("repair", [True, False])
def test_missing_edge_at_high_whole_run_similarity(samples, side, repair):
    t = "회의 시간을 확인해주세요"
    parts = [PARTS[0], (t, *PARTS[1][1:]), PARTS[2]]
    local = ("Korean", t[1:] if side == "start" else t[:-1])
    model = Models([[LOCAL[0], local, LOCAL[2]], [("Korean", t) if repair else local]], parts)
    ev, = ac.align_rows([source(parts)[1]], model, ".", precut=True, global_mode="skip")
    failed, = ev["first_attempt"]
    assert failed["reason"] == "switch_edge" and failed["local_asr"]["similarity"] > .9
    assert model.aligned[1] == [("ko", 500, 4500)]
    assert ev["issues"] == ([] if repair else ["switch_edge"])
    assert ("words" in ev) == repair


@pytest.mark.parametrize("prediction,strong,issue", [
    (("Korean", "네"), False, "switch_gap"),
    (ValueError("bad probe"), False, "switch_probe_failed"),
    (("", ""), True, "switch_gap"),
    (("", ""), False, None),
])
def test_only_probe_active_gap_and_never_add_hypotheses(samples, prediction, strong, issue):
    # Extra sound inside the second uncovered interval. Leave the exact
    # first/last sample of each request intact for the model double.
    begin, end = (3020, 3300) if strong else (3060, 3140)
    samples[begin*16:end*16] += np.tile([1., -1.], (end-begin)*8)
    model = Models([[FULL], LOCAL, [prediction]])
    row, job = source()
    ev, = ac.align_rows([job], model, ".", precut=True)
    assert model.recognized[2] == [(2900, 3420)]
    assert [c["risk"] for c in ev["switches"]] == [False, True]
    assert ev["switches"][1]["strong"] == strong
    assert ev["issues"] == ([issue] if issue else [])
    status, output, _, _, _ = finish(row, job, ev)
    assert status["ok"] == (issue is None) and status["probes"] == 1
    assert "네".encode() not in output
    if not issue:
        ev["switches"][1]["probes"].clear()
        assert finish(row, job, ev)[0]["issues"] == ["invalid_output"]


def test_duration_buckets_preserve_input_order_and_pad_budget():
    items = [2, 10, 7, 1, 4, 8, 7]
    calls = []

    def predict(part):
        calls.append(part)
        assert max(part) * len(part) <= 18 and len(part) <= 3
        return [str(n) for n in part]

    assert ac._audio_batches(items, predict, 3, int, budget=18) == list(map(str, items))
    assert calls == [[10], [8, 7], [7, 4], [2, 1]]


def test_disordered_old_hints_cannot_produce_an_empty_crop():
    units = [dict(start_ms=6100, end_ms=7200, lang="zh", text="明天"),
             dict(start_ms=1300, end_ms=1550, lang="zh", text="见。")]
    r = ac.Run(0, 0, units, np.ones(8000*16), 8000)
    audio, text, lang = r.request(640)
    assert r.window == (660, 7840)
    assert len(audio) == (7840-660)*16 and text == "明天 见。" and lang == "zh"


def test_actual_single_window_budget_before_inference(monkeypatch):
    monkeypatch.setattr(ac, "read_audio", lambda *_: (np.ones(96000*16, np.float32), 96000))
    model = Models([])
    ev, = ac.align_rows([source(PARTS[:1])[1]], model, ".", precut=True)
    assert ev["issues"] == ["abnormal_duration"]
    assert not model.aligned and not model.recognized
