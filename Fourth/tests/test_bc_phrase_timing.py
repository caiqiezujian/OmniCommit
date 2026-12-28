"""Regressions for genuine Qwen timing anomalies at 1 s commit boundaries."""
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_switch_policy import LOCAL, PARTS, Models, finish, samples, source, word
from bc_realign import acoustic as ac, phrase_timing, quality, screen_sft


def _fix(values):
    # A deterministic candidate for one backward step, not a speech model.
    return np.maximum.accumulate(values).tolist()


def _project(texts, words, fix=_fix, trace=None):
    return ac.project_run([dict(text=t) for t in texts], words, 0, 3000, fix=fix, trace=trace)


def test_same_raw_overlap_rejected_in_strict_mode_but_preserves_commit_and_text_in_v2():
    raw = [word("我", 0, 240), word("们", 240, 400), word("今", 320, 560),
           word("天", 560, 560), word("去", 560, 800), word("北京", 800, 1200)]
    units = ["我们今天，", "去北京。"]
    with pytest.raises(ValueError, match="previous end 400"):
        _project(units, raw, None)
    trace = []
    result = _project(units, raw, trace=trace)
    assert result == [[raw[0], raw[1], word("今天，", 400, 560)], [raw[4], word("北京。", 800, 1200)]]
    assert trace == [dict(unit=1, flags=["overlap", "zero"], previous_ms=0,
                          raw=[["我", 0, 240], ["们", 240, 400], ["今", 320, 560], ["天", 560, 560]],
                          applied_ms=[[0, 240], [240, 400], [400, 560]], joined=1)]
    assert raw[2]["start_ms"] == 320


def test_valid_spans_do_not_call_correction_and_keep_original_display():
    clean = [word("Pronto", 0, 400), word("ora", 480, 720)]
    fix = MagicMock(side_effect=AssertionError("no fix for clean tokens"))
    assert _project(["Pronto,", " ora."], clean, fix) == _project(["Pronto,", " ora."], clean, None)
    with pytest.raises(ValueError, match="exactly cover"):
        _project(["原文"], [word("译文", 0, 0)], fix)
    fix.assert_not_called()


def test_adjacent_phrase_repair_does_not_move_first_second_release():
    raw = [word("先", 400, 1000), word("后", 920, 1200)]
    assert _project(["先", "后"], raw) == [[raw[0]], [word("后", 1000, 1200)]]
    with pytest.raises(ValueError, match="overlap with previous phrase"):
        _project(["先", "后"], [raw[0], word("后", 919, 1200)])


@pytest.mark.parametrize("raw,expected", [
    ([(40, 40), (40, 280)], [(40, 280)]),
    ([(0, 160), (160, 80), (160, 480)], [(0, 160), (160, 480)]),
    ([(0, 160), (160, 160), (160, 160), (240, 400)], [(0, 160), (240, 400)]),
    ([(0, 240), (480, 480), (480, 640)], [(0, 240), (480, 640)]),
])
def test_zero_or_small_reversal_can_only_join_a_timed_neighbour(raw, expected):
    text = "我们今天"[:len(raw)]
    out, = _project([text], [word(s, a, b) for s, (a, b) in zip(text, raw)])
    assert "".join(t["text"] for t in out) == text
    assert [(t["start_ms"], t["end_ms"]) for t in out] == expected


@pytest.mark.parametrize("raw,reason", [
    ([(20, 20)], "no_anchor"),
    ([(0, 80), (880, 880)], "zero_isolated"),
    ([(0, 160), (160, 160), (160, 160), (160, 160)], "zero_chain"),
    ([(0, 480), (320, 240), (480, 560)], "large_reversal"),
    ([(0, 640), (160, 800)], "large_reversal"),
    ([(0, 320), (320, 3001)], "out_of_range"),
    ([(-1, 80)], "out_of_range"),
])
def test_no_manufactured_timestamps(raw, reason):
    trace = []
    with pytest.raises(ValueError):
        _project(["甲" * len(raw)], [word("甲", a, b) for a, b in raw], trace=trace)
    assert trace[0]["rejected"] == reason
    assert "applied_ms" not in trace[0]


def test_no_interpolation_no_cross_phrase_zero_no_ctc_repair():
    with pytest.raises(ValueError, match="interpolated"):
        _project(["甲乙"], [word("甲", 0, 200), word("乙", 160, 480)], lambda x: [0, 180, 180, 480])
    with pytest.raises(ValueError, match="positive acoustic bounds"):
        _project(["甲", "乙"], [word("甲", 0, 160), word("乙", 160, 160)])
    run = ac.Run(0, 0, [dict(lang="ar", text="نعم")], None, 1000, window=(0, 1000))
    run.accept([word("ن", 0, 240), word("عم", 160, 480)], _fix)
    assert run.problem[0] == "alignment_failed" and not run.timing


def test_installed_qwen_fix_called_only_after_token_ownership_is_known(monkeypatch):
    qwen = MagicMock()
    processor = qwen.Qwen3ForcedAligner.from_pretrained.return_value.aligner_processor
    official = processor.fix_timestamp
    official.side_effect = _fix
    monkeypatch.setitem(sys.modules, "qwen_asr", qwen)
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    args = Obj(asr_model="a", align_model="b", ctc_model=None, alignment_policy=phrase_timing.POLICY)
    model = ac.Models(args, "cpu")
    assert processor.fix_timestamp(np.array([0, 320, 240, 640])) == [0, 320, 240, 640]
    out, = _project(["甲乙"], [word("甲", 0, 320), word("乙", 240, 640)], model.timestamp_fix)
    assert out[-1]["start_ms"] == 320
    official.assert_called_once()


def test_repaired_zh_ko_zh_goes_through_switch_checks_rebuild_and_sft(samples):
    row, job = source()
    model = Models([LOCAL])
    model.timestamp_fix = _fix
    predict = model.align

    def misordered(requests):
        preds = predict(requests)
        preds[0] = [word("我们", 100, 720), word("开", 640, 1200), word("始", 1200, 1200),
                    word("吧", 1200, 1750)]
        return preds

    model.align = misordered
    result, = ac.align_rows([job], model, ".", precut=True, global_mode="skip")
    assert not result["issues"] and len(result["switches"]) == 2
    assert len(model.aligned) == 1 and len(model.recognized[0]) == 3
    status, out, audit, _, _ = finish(row, job, result)
    assert status["ok"] and screen_sft.assess("B", 1, out, audit, True, 2000) == (["ko", "zh"], None)
    job["original_line"] = 1
    stats = quality.Stats(1, False)
    stats.add(job, result)
    assert stats.timing["adjusted_passed_rows"] == stats.timing["joined_tokens"] == 1
    assert "timing_adjusted" in stats.examples


def test_repair_never_crosses_a_speaker_switch():
    a = ac.Run(0, 0, [dict(lang="zh", speaker="1", text="好")], None, 900, window=(0, 900))
    b = ac.Run(0, 1, [dict(lang="zh", speaker="2", text="行")], None, 900, window=(0, 900))
    a.accept([word("好", 0, 400)], _fix)
    b.accept([word("行", 399, 800)], _fix)
    ac._verify_neighbors([a, b])
    assert a.problem[0] == b.problem[0] == "switch_error"


def test_bounded_shared_interval_preserves_real_phrase_end_and_saves_raw_observations():
    pairs = [(53260, 53980), (53980, 54060), (54060, 54540), (54540, 54940), (54540, 55420)]
    raw = [word(t, a, b) for t, (a, b) in zip("abcde", pairs)]
    with pytest.raises(ValueError, match="54940 -> 54540"):
        ac.project_run([dict(text="a b c d e.")], raw, 0, 56000, fix=_fix)
    trace = []
    out, = ac.project_run([dict(text="a b c d e.")], raw, 0, 56000, fix=_fix, trace=trace, bounded=True)
    assert out[-1] == word("d e.", 54540, 55420)
    assert "".join(w["text"] for w in out) == "a b c d e."
    assert trace[0]["shared_pairs"] == trace[0]["joined"] == 1
    assert trace[0]["raw"][-2:] == [["d", 54540, 54940], ["e", 54540, 55420]]


@pytest.mark.parametrize("pairs,reason", [
    ([(0, 480), (480, 800), (400, 880)], "large_reversal"),
    ([(100, 800), (100, 640)], "large_reversal"),
    ([(0, 400), (0, 1200)], "large_reversal"),
    ([(0, 400), (0, 880), (560, 1040)], "large_reversal"),
    ([(0, 400), (0, 880), (880, 2080)], "large_reversal"),
    ([(7200, 7200), (7440, 7680), (7680, 8080)], "zero_isolated"),
    ([(12210, 12210), (11890, 12130)], "no_anchor"),
    ([(42990, 43310), (43150, 43230), (43310, 43470), (43470, 43550), (44030, 46000)],
     "out_of_range"),
])
def test_v3_no_invented_boundary_or_hidden_held_word(pairs, reason):
    trace = []
    with pytest.raises(ValueError):
        ac.project_run([dict(text="a"*len(pairs))], [word("a", a, b) for a, b in pairs],
                       0, 45000, fix=_fix, trace=trace, bounded=True)
    assert trace[0]["rejected"] == reason


def test_v3_does_not_merge_across_phrase_even_if_native_check_accepts():
    with pytest.raises(ValueError, match="overlap with previous phrase"):
        ac.project_run([dict(text="a"), dict(text="bc")],
                       [word("a", 0, 3120), word("b", 2880, 3120), word("c", 3120, 3520)],
                       0, 3900, fix=_fix, bounded=True)


class JointModels(Models):
    bounded = True
    timestamp_fix = staticmethod(_fix)

    def align_joint(self, batch):
        (wav, phrases, duration), = batch
        assert self.clip(wav) == (0, 5000) and duration == 5000
        assert phrases == [(p[0], lang) for p, lang in zip(PARTS, ("Chinese", "Korean", "Chinese"))]
        return [([[word(t, a, b)] for t, a, b, *_ in PARTS], dict(valid=True))]


def test_joint_alignment_retains_language_switch_asr_and_sft_mapping(samples):
    row, job = source()
    model = JointModels([LOCAL])
    ev, = ac.align_rows([job], model, ".", precut=True, global_mode="skip")
    assert not model.aligned and ev["issues"] == []
    assert model.recognized == [[(20, 1830), (2020, 2980), (3340, 4930)]]
    assert all(run["window_ms"] == (0, 5000) and run["joint"] for run in ev["runs"])
    assert len(ev["switches"]) == 2 and "first_attempt" not in ev
    status, out, audit, _, _ = finish(row, job, ev)
    assert status["ok"] and screen_sft.assess("B", 1, out, audit, True, 2000) == (["ko", "zh"], None)
    stats = quality.Stats(1, False)
    stats.add(dict(job, original_line=11), ev)
    assert stats.timing["joint_direct_rows"] == stats.timing["native_valid_rows"] == 1


@pytest.mark.parametrize("repair", [True, False])
def test_joint_retry_only_the_unverified_owner_in_a_bounded_window(samples, repair):
    _, job = source()
    mismatch = ("Chinese", "请稍等")
    model = JointModels([[LOCAL[0], mismatch, LOCAL[2]], [LOCAL[1] if repair else mismatch]])
    ev, = ac.align_rows([job], model, ".", precut=True, global_mode="skip")
    assert model.aligned == [[("ko", 1750, 3420)]]
    assert ev["issues"] == ([] if repair else ["language_mismatch"])
    assert ev["first_attempt"][0]["joint"]
    assert ev["runs"][1]["uncapped_window_ms"] == (500, 4500)
    assert "joint" not in ev["runs"][1]
    assert ("words" in ev) is repair
    stats = quality.Stats(1, False)
    stats.add(dict(job, original_line=11), ev)
    assert stats.timing["guarded_runs"] == stats.timing["retried_rows"] == 1
    assert stats.timing["native_only_rows"] == int(not repair)
    assert stats.timing["joint_passed_rows"] == int(repair)
    assert stats.timing["joint_direct_rows"] == 0
    assert "整条对齐 1 行" in quality.markdown(stats, "pilot", True)


@pytest.mark.parametrize("tag", ["overlap", "suspected_overlap"])
def test_v3_known_overlap_uses_local_alignment_and_rejects_cut_at_crop_edge(samples, tag):
    _, job = source()
    model = JointModels([[LOCAL[0], ("Chinese", "请稍等"), LOCAL[2]]])
    predict = model.align

    def touches_edge(requests):
        result = predict(requests)
        if len(requests) == 1:
            result[0][0]["start_ms"] = 0
        return result

    model.align = touches_edge
    ev, = ac.align_rows([dict(job, **{tag: True})], model, ".", precut=True, global_mode="skip")
    assert model.aligned[0][1] == ("ko", 1460, 3540)
    assert model.aligned[1] == [("ko", 1750, 3420)]
    assert "joint_check" not in ev
    assert ev["issues"] == ["switch_error"] and "words" not in ev


def test_v3_does_not_force_unordered_or_ctc_runs_onto_one_clock():
    def run(a, b, lang):
        return ac.Run(0, 0, [dict(lang=lang, start_ms=a, end_ms=b)], None, 5000)

    first = run(0, 2200, "zh")
    first.window = first.search(640)
    assert not ac._joint_eligible({}, [first, run(2100, 2900, "ko")])
    assert not ac._joint_eligible({}, [first, run(2200, 2900, "th")])
    assert ac._bounded_retry([first, run(2100, 2900, "ko")], 0, 1600) == first.window
    first.duration = 90001
    assert not ac._joint_eligible({}, [first, run(2300, 2900, "ko")])
