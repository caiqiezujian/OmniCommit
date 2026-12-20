"""Raw held-out timestamped rows use the same speech boundaries as Fourth SFT."""
import json
import wave

import pytest

from asr_gspo.data import prepare_record
from asr_gspo.protocol import initial_messages
from fourth_asr.chunk_refs import decode_chunk_ref


@pytest.fixture()
def source(tmp_path):
    with wave.open(str(tmp_path / "speech.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32000 * 5))
    texts = ["<zh><spk1>几点？<zh><spk2>九点。", "<ko><spk2>오전 ",
             "<ko><spk2>아홉 시요.", "<en><spk3> OK."]
    return {
        "audios": ["speech.wav"],
        "messages": [{"role": "user", "content": "<audio>secret"},
                     {"role": "assistant", "content": "".join(texts)}],
        "output": {"segments": [{"source_text": text, "action": "WAIT"} for text in texts]},
        "timestamps": [
            dict(start_ms=0, end_ms=1900, spans=[
                dict(start_ms=10, end_ms=750, language="zh", speaker="spk1", text_plain="几点？"),
                dict(start_ms=1000, end_ms=1840, language="zh", speaker="spk2", text_plain="九点。")]),
            dict(start_ms=2050, end_ms=2900, text_plain="오전 "),
            dict(start_ms=3090, end_ms=3990, spans=[], text="<ko><spk2>아홉 시요."),
            dict(start_ms=4020, end_ms=4600, spans=None, source_text="<en><spk3> OK.")],
    }


def build(row, root):
    before = json.dumps(row)
    prepared = prepare_record(row, root, timing_mode="span-first")
    assert json.dumps(row) == before
    assert prepared["messages"] == initial_messages()
    assert len(prepared["audios"]) == 1 and decode_chunk_ref(prepared["audios"][0])["end"] == 1
    return json.loads(prepared["asr_task"])


@pytest.mark.parametrize("annotation", ["object", "string", "absent"])
def test_span_first_exact_offsets_and_attribution(tmp_path, source, annotation):
    if annotation == "string":
        source["output"] = json.dumps(source["output"])
    elif annotation == "absent":
        del source["output"]
    for i, t in enumerate(source["timestamps"], 1):
        t["index"] = i
    source["timestamps"].reverse()
    task = build(source, tmp_path)
    assert task["reference_text"] == "几点？九点。오전 아홉 시요. OK."
    assert task["bucket"] == "switch" and task["timing_mode"] == "span-first"
    assert task["end_policy"] == "eof" and len(task["chunks"]) == 5
    assert "WAIT" not in json.dumps(task) and "secret" not in json.dumps(task)
    assert [(a["text"], a["start_ms"], a["end_ms"]) for a in task["alignment"]] == [
        ("几点？", 10, 750), ("九点。", 1000, 1840), ("오전 ", 2050, 2900),
        ("아홉 시요.", 3090, 3990), (" OK.", 4020, 4600)]
    for item in task["alignment"] + task["attribution_spans"]:
        assert item["text"] == task["reference_text"][item["char_start"]:item["char_end"]]
    last = len("几点？九点。오전 아홉 시요.")
    assert task["speaker_changes"] == [3, 6, last]
    assert task["physical_speaker_changes"] == [3, last]
    assert task["language_changes"] == [6, last]
    assert task["speaker_scorable"]


def test_child_time_seconds_and_overlap(tmp_path, source):
    first = source["timestamps"][0]
    first["spans"][1].update(start_ms=200, end_ms=500)
    for stamp in [first, *first["spans"]]:
        stamp.update(start=stamp.pop("start_ms") / 1000, end=stamp.pop("end_ms") / 1000)
    assert [a["end_ms"] for a in build(source, tmp_path)["alignment"][:2]] == [750, 500]


def test_normalize_linebreaks_and_blank_spans_as_in_recast(tmp_path, source):
    source["messages"][-1]["content"] = "<en><spk1>Hello world\nagain."
    source["output"]["segments"] = [{"source_text": "Hello world"}, {"source_text": "again."}]
    source["timestamps"] = [dict(start_ms=0, end_ms=3400, spans=[
        dict(start_ms=i * 1000, end_ms=i * 1000 + 750, language="en", speaker="spk1", text=text)
        for i, text in enumerate(("Hello", " ", "world"))]), dict(start_ms=3500, end_ms=4120)]
    task = build(source, tmp_path)
    assert task["reference_text"] == "Hello world again."
    assert [(item["text"], item["end_ms"]) for item in task["alignment"]] == [
        ("Hello", 750), (" world", 2750), (" again.", 4120)]


def test_mixed_untimed_switch_has_no_invented_onset(tmp_path, source):
    del source["timestamps"][0]["spans"]
    task = build(source, tmp_path)
    assert task["alignment"][0] == dict(text="几点？九点。", start_ms=0, end_ms=1900,
                                         char_start=0, char_end=6)
    assert "switches" not in task
    assert task["speaker_changes"][0] == 3


@pytest.mark.parametrize("mutate,reason", [
    (lambda r: r.pop("timestamps"), "timestamps"),
    (lambda r: r.update(timestamps=[]), "timestamps"),
    (lambda r: r["timestamps"][1].pop("start_ms"), "start_ms"),
    (lambda r: r["timestamps"][1].update(trusted=False), "not trusted"),
    (lambda r: r["timestamps"][2].update(spans="bad"), "spans"),
    (lambda r: r["timestamps"][0]["spans"][0].update(end_ms=2000), "outside"),
    (lambda r: r["timestamps"][0]["spans"][0].update(language="en"), "attribution"),
    (lambda r: r["timestamps"][0]["spans"][0].update(text_plain="几时？"), "differs"),
    (lambda r: r["timestamps"][0]["spans"].pop(), "cover"),
    (lambda r: r["timestamps"][1].update(start_ms=800), "chronological"),
    (lambda r: r["output"].update(error="failed"), "unsuccessful"),
    (lambda r: r["output"]["segments"][1].update(source_text="오후 "), "differs"),
    (lambda r: (r.pop("output"), r["timestamps"][1].pop("text_plain")), "lacks text"),
])
def test_reject_invalid_timing_or_reference(tmp_path, source, mutate, reason):
    mutate(source)
    with pytest.raises(ValueError, match=reason):
        build(source, tmp_path)


def test_legacy_speaker_only_and_tail_policy(tmp_path, source):
    with pytest.raises(ValueError, match="keep"):
        prepare_record(source, tmp_path, timing_mode="span-first", tail_policy="short-open")
    source["timestamps"][2].pop("spans")
    legacy = json.loads(prepare_record(source, tmp_path, timing_mode="aligned")["asr_task"])
    assert legacy["speaker_changes"] == [3, len("几点？九点。오전 아홉 시요.")]
    assert "language_changes" not in legacy and "physical_speaker_changes" not in legacy
