"""Exercise the B/C alignment pipeline with deterministic model outputs on CPU."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import acoustic, precut, resegment_text


def word(text, start, end):
    return dict(text=text, start_ms=start, end_ms=end)


def span(text, start, end, lang="zh", speaker="spk1", **extra):
    return dict(text_plain=text, start_ms=start, end_ms=end, language=lang, speaker=speaker, **extra)


def recording(*spans):
    text = "".join(f"<{s['language']}><{s['speaker']}>{s['text_plain']}" for s in spans)
    stamp = dict(index=1, start_ms=0, end_ms=6200, source_text=text, spans=list(spans))
    return dict(audios=["clean.wav"], duration_ms=6200, timestamps=[stamp],
                messages=[dict(role="assistant", content=text)],
                output=dict(segments=[dict(source_text=text)]))


@pytest.fixture
def models(monkeypatch):
    # Sample values encode their original indices to check both crop endpoints.
    samples = np.arange(6200 * 16, dtype=np.float32)
    monkeypatch.setattr(acoustic, "read_audio", lambda row, root: (samples, 6200))
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    monkeypatch.setitem(sys.modules, "qwen_asr", MagicMock())
    args = SimpleNamespace(asr_model="asr", align_model="fa", ctc_model=None, batch_size=8)
    return acoustic.Models(args, "cpu")


def clip_bounds(audio):
    samples, rate = audio
    assert rate == 16000
    return int(samples[0]) // 16, (int(samples[-1]) + 1) // 16


def transcript(language, text):
    return SimpleNamespace(language=language, text=text)


def aligned(left, *tokens):
    # Return seconds relative to the requested audio, as Qwen does.
    return SimpleNamespace(items=[
        SimpleNamespace(text=text, start_time=(start-left) / 1000, end_time=(end-left) / 1000)
        for text, start, end in tokens
    ])


def switched(models, *, local=("Korean", "안녕하세요"), overlap=False, repair=True):
    row = recording(span("谢谢", 100, 620), span("各位！", 700, 1100),
                    span("안녕하세요.", 1800, 2650, "ko"), span("明天见。", 3300, 4350),
                    span("再见！", 4850, 5700, speaker="spk2"))
    asr = dict(zh=transcript("Chinese", "谢谢各位"), ko=transcript(*local),
               tomorrow=transcript("Chinese", "明天见"), bye=transcript("Chinese", "再见"))
    models.asr.transcribe.side_effect = [
        [transcript("Chinese", "谢谢各位안녕하세요明天见再见")],
        [asr["zh"], asr["ko"], asr["tomorrow"], asr["bye"]],
        [asr["zh"], asr["ko"]] if overlap else [asr["ko"]],
    ]

    def infer(audio, text, language):
        collide = overlap and (not repair or len(audio) == 4)
        times = {
            "谢谢 各位！": [("谢谢", 120, 530), ("各位", 660, 1470 if collide else 1060)],
            "안녕하세요.": [("안녕하세요", 1420 if collide else 1810, 2620)],
            "明天见。": [("明天见", 3250, 4210)],
            "再见！": [("再见", 4810, 5750)],
        }
        return [aligned(clip_bounds(x)[0], *times[t]) for x, t in zip(audio, text)]

    models.fa.align.side_effect = infer
    result, = acoustic.align_rows([row], models, ".")
    return result


def test_code_switch_and_same_language_speaker_change(models):
    result = switched(models)
    assert not result["issues"]
    assert [(r["lang"], r["speaker"], r["unit_count"]) for r in result["runs"]] == [
        ("zh", "spk1", 2), ("ko", "spk1", 1), ("zh", "spk1", 1), ("zh", "spk2", 1)
    ]
    assert result["words"] == [
        [word("谢谢", 120, 530)], [word("各位！", 660, 1060)],
        [word("안녕하세요.", 1810, 2620)], [word("明天见。", 3250, 4210)],
        [word("再见！", 4810, 5750)],
    ]
    call, = models.fa.align.call_args_list
    assert call.kwargs["language"] == ["Chinese", "Korean", "Chinese", "Chinese"]
    full, local = models.asr.transcribe.call_args_list
    assert full.kwargs["language"] is local.kwargs["language"] is None
    assert [clip_bounds(x) for x in full.kwargs["audio"]] == [(0, 6200)]
    assert [clip_bounds(x) for x in local.kwargs["audio"]] == [
        (40, 1140), (1730, 2700), (3170, 4290), (4730, 5830)
    ]


def precut_job(row, cuts):
    job, attribution = resegment_text.build(row)
    data = resegment_text.project(job, attribution, cuts)
    return dict(merged_line=100, audio=data["audio"], units=list(precut._targets(row, data)))


def test_new_cut_crosses_old_spans_but_never_crosses_speaker_or_language(models):
    import json
    from fourth_asr.timestamped_source import parse_record

    source = recording(span("谢谢", 100, 620), span("各位！", 700, 1100),
                       span("안녕하세요.", 1800, 2650, "ko"), span("明天见。", 3300, 4350),
                       span("再见！", 4850, 5700, speaker="spk2"))
    source["output"] = json.dumps(source["output"])
    job = precut_job(source, [[5], [6], [4], [3]])
    assert job["units"][0]["search_ms"] == [100, 1100]
    models.asr.transcribe.side_effect = [
        [transcript("Chinese", "谢谢各位안녕하세요明天见再见")],
        [transcript("Chinese", "谢谢各位"), transcript("Korean", "안녕하세요"),
         transcript("Chinese", "明天见"), transcript("Chinese", "再见")],
    ]
    models.fa.align.return_value = [
        aligned(0, ("谢谢", 120, 530), ("各位", 660, 1060)),
        aligned(1160, ("안녕하세요", 1810, 2620)),
        aligned(2660, ("明天见", 3250, 4210)),
        aligned(4210, ("再见", 4810, 5750)),
    ]
    evidence, = acoustic.align_rows([job], models, ".", precut=True)
    assert not evidence["issues"]
    assert models.fa.align.call_args.kwargs["text"] == ["谢谢各位！", "안녕하세요.", "明天见。", "再见！"]
    result = precut.rebuild(source, job, evidence)
    assert result["messages"] == source["messages"] and isinstance(result["output"], str)
    assert [(s["language"], s["speaker"], s["start_ms"], s["end_ms"]) for s in result["timestamps"]] == [
        ("zh", "spk1", 120, 1060), ("ko", "spk1", 1810, 2620),
        ("zh", "spk1", 3250, 4210), ("zh", "spk2", 4810, 5750)]
    assert [u.text for u in parse_record(result, 6200, release_on="timed-span")] == [
        "谢谢各位！", "안녕하세요.", "明天见。", "再见！"]
    evidence["words"][2][0]["start_ms"] = 2300
    with pytest.raises(ValueError, match="声学时间无效"):
        precut.rebuild(source, job, evidence)


@pytest.mark.parametrize("code,language,body", [("th", "Thai", "สวัสดี"), ("ar", "Arabic", "مرحبا")])
def test_precut_ctc_required_for_unsupported_qwen_language(models, code, language, body):
    source = recording(span(body, 0, 900, code))
    job = precut_job(source, [[len(body)]])
    models.asr.transcribe.return_value = [transcript(language, body)]
    result, = acoustic.align_rows([job], models, ".", precut=True)
    assert result["issues"] == ["unsupported_language"] and "words" not in result
    models.ctc = MagicMock()
    models.ctc.align.return_value = [word(body, 30, 1100)]
    result, = acoustic.align_rows([job], models, ".", precut=True)
    assert not result["issues"]
    assert precut.rebuild(source, job, result)["timestamps"][0]["backend"] == "ctc"
    models.fa.align.assert_not_called()


@pytest.mark.parametrize("hypothesis,reason", [
    (("Chinese", "你好"), "language_mismatch"),
    (("Korean", "안녕"), "text_mismatch"),
    (("Korean", ""), "text_mismatch"),
])
def test_global_match_cannot_hide_local_translation_or_omission(models, hypothesis, reason):
    result = switched(models, local=hypothesis)
    assert result["asr"]["similarity"] == 1.0
    assert result["issues"] == [reason] and "words" not in result
    assert result["runs"][1]["local_asr"]["text"] == hypothesis[1]
    assert models.fa.align.call_args.kwargs["language"] == ["Korean"]
    assert len(models.fa.align.call_args_list) == 2


@pytest.mark.parametrize("repair", [True, False])
def test_only_overlapping_neighbors_retry_in_wider_windows(models, repair):
    result = switched(models, overlap=True, repair=repair)
    assert [r["reason"] for r in result["first_attempt"]] == ["switch_error"] * 2
    first, retry = models.fa.align.call_args_list
    assert [clip_bounds(x) for x in first.kwargs["audio"][:2]] == [(0, 1740), (1160, 3290)]
    assert [clip_bounds(x) for x in retry.kwargs["audio"]] == [(0, 2700), (200, 4250)]
    if repair:
        assert not result["issues"]
        assert result["words"][1:3] == [[word("各位！", 660, 1060)], [word("안녕하세요.", 1810, 2620)]]
    else:
        assert result["issues"] == ["switch_error"] and "words" not in result


def test_thai_ctc_dispatch_preserves_order_in_mixed_batch(models):
    samples = np.arange(16000, dtype=np.float32)
    models.fa.align.return_value = [aligned(0, ("你", 0, 400)), aligned(0, ("안녕", 30, 550))]
    models.ctc = MagicMock()
    models.ctc.align.return_value = [word("ที่", 10, 100), word("ดี", 140, 300)]
    batch = [(samples, "你", "zh"), (samples, "ที่ดี", "th"), (samples, "안녕", "ko")]
    assert models.align(batch) == [
        [word("你", 0, 400)], [word("ที่", 10, 100), word("ดี", 140, 300)], [word("안녕", 30, 550)]
    ]
    assert models.fa.align.call_args.kwargs["language"] == ["Chinese", "Korean"]
    models.ctc.align.assert_called_once_with(samples, "ที่ดี", "th")
    models.ctc = None
    assert isinstance(models.align(batch[1:2])[0], ValueError)


def test_numeric_reading_is_aligned_and_display_numeral_stays_atomic(models):
    row = recording(span("请拨“123”。", 200, 1600, alignment_text="请拨一二三"))
    models.asr.transcribe.return_value = [transcript("Chinese", "请拨一二三")]
    models.fa.align.return_value = [aligned(0, ("请拨", 150, 540), ("一", 600, 810),
                                          ("二", 840, 1150), ("三", 1260, 1450))]
    result, = acoustic.align_rows([row], models, ".")
    assert models.fa.align.call_args.kwargs["text"] == ["请拨一二三"]
    assert result["words"] == [[word("请拨", 150, 540), word("“123”。", 600, 1450)]]


@pytest.mark.parametrize("bad", [(-1, 100), (10, 10), (90, 20), (0, 151), (151, 6201)])
def test_bad_raw_times_rejected_without_interpolation(models, bad):
    raw = np.array([*bad, 150, 230])
    assert models.fa.aligner_processor.fix_timestamp(raw) == raw.tolist()
    models.fa.align.return_value = [aligned(0, ("你", *bad), ("好", 150, 230))]
    models.asr.transcribe.return_value = [transcript("Chinese", "你好")]
    result, = acoustic.align_rows([recording(span("你好", 0, 500))], models, ".")
    assert result["issues"] == ["alignment_failed"] and "words" not in result


def test_nonfinite_qwen_result_isolated_from_valid_neighbors(models):
    def infer(audio, text, language):
        return [aligned(0, (t, 50, float("nan") if t == "乙" else 380)) for t in text]

    models.fa.align.side_effect = infer
    models.asr.transcribe.return_value = [transcript("Chinese", t) for t in "甲乙丙"]
    rows = [recording(span(t, 0, 500)) for t in "甲乙丙"]
    first, bad, last = acoustic.align_rows(rows, models, ".")
    assert first["words"] == [[word("甲", 50, 380)]]
    assert bad["issues"] == ["alignment_failed"] and "words" not in bad
    assert last["words"] == [[word("丙", 50, 380)]]


@pytest.mark.parametrize("tokens", [
    [word("甲乙", 0, 390)],  # A token crosses two source units.
    [word("甲", 0, 200), word("丙", 220, 390)],
    [word("甲", 0, 200), word("乙", 220, 390), word("丙", 400, 450)],
])
def test_projection_requires_exact_coverage_per_unit(tokens):
    with pytest.raises(ValueError):
        acoustic.project_run([{"text": "甲"}, {"text": "乙"}], tokens, 100, 600)


def test_unknown_local_language_does_not_pass_even_if_text_matches(models):
    row = switched(models, local=("", "안녕하세요"))
    assert row["issues"] == ["language_mismatch"]


def test_misleading_old_reading_cannot_approve_an_unrelated_transcript(models):
    row = recording(span("今天北京下雨", 0, 3500, alignment_text="明天上海晴天"))
    models.asr.transcribe.return_value = [transcript("Chinese", "明天上海晴天")]
    result, = acoustic.align_rows([row], models, ".")
    assert result["issues"] == ["text_mismatch"]
    models.fa.align.assert_not_called()


@pytest.mark.parametrize("bad", [None, True, 43.5])
def test_non_integer_time_is_not_valid(bad):
    with pytest.raises(ValueError):
        acoustic.project_run([{"text": "甲"}], [word("甲", bad, 100)], 0, 600)


def test_invalid_old_hints_only_search_the_whole_audio_for_single_voice(models):
    from bc_realign.run import combine
    row = recording(span("明天", 300, 100, "cmn"), span("开会。", 100, 100, "cmn"))
    models.asr.transcribe.return_value = [transcript("Chinese", "明天开会。")]
    models.fa.align.return_value = [aligned(0, ("明天", 200, 980), ("开会", 3100, 3960))]
    result, = acoustic.align_rows([row], models, ".")
    assert not result["issues"] and result["whole_recording_search"]
    assert result["runs"][0]["lang"] == "zh"
    assert models.fa.align.call_args.kwargs["language"] == ["Chinese"]
    assert clip_bounds(models.fa.align.call_args.kwargs["audio"][0]) == (0, 6200)
    updated, _, _ = combine(row, result, {"cuts": [[1], [1]]})
    assert [(s["language"], s["start_ms"], s["end_ms"]) for s in updated["timestamps"][0]["spans"]] == [
        ("cmn", 200, 980), ("cmn", 3100, 3960)]
    assert row["timestamps"][0]["spans"][0]["end_ms"] == 100
    mixed = recording(span("明天", 300, 100), span("tomorrow", 300, 400, "en"))
    assert acoustic.align_rows([mixed], models, ".")[0]["issues"] == ["invalid_source"]
