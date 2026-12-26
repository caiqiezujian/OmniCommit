"""Exercise the read-only audit on final SFT labels, including mixed-duration rows."""
from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]

import audit_sft_quality as audit
from fourth_asr.chunk_refs import encode_chunk_ref
from fourth_asr.protocol import DIRECT, WAIT, SPK_CHANGE, EOS
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS, FOCUSED_SPEAKER_DIGITS


def row(parts, name="/audio/session.wav", durations=None, *, silent=False, hints=(), opened=False,
        deferred=()):
    time = 0
    messages = [dict(role="system", content=ENTITY_SPEAKER_DIGITS)]
    events = [dict(turn=1, kind="silence_only")] if silent else []
    audios = []
    for i, part in enumerate(parts, 1):
        length = durations[i-1] if durations else 1
        audios.append(encode_chunk_ref(name, time, time + length, max(.5, length)))
        time += length
        user = "Entity Reference: 呃, 啊, um, 嗯, Pinot Noir\n<audio>" if i in hints else "<audio>"
        reply = WAIT if part is None else DIRECT + part
        messages.extend([dict(role="user", content=user), dict(role="assistant", content=reply)])
        if SPK_CHANGE in reply:
            events.append(dict(kind="speaker_change", turn=i))
        if i in deferred:
            events.append(dict(kind="switch_deferred", turn=i))
    events.append(dict(kind="annotation_end" if opened else "audio_end", turn=len(parts)))
    if not opened:
        messages.extend([dict(role="user", content=EOS), dict(role="assistant", content=WAIT)])
    return dict(audios=audios, messages=messages,
                recast=dict(source_audio=str(name), events=events, chunk_ms=1000, merged_units=0,
                            supervised_frames=round(time*16000), source_frames=round(time*16000)+int(opened)))


def save(path, records):
    path.write_bytes(b"\xef\xbb\xbf" + b"\r\n".join(
        item if isinstance(item, bytes) else json.dumps(item, ensure_ascii=False).encode() for item in records))
    return path


def execute(train, name="out", **options):
    folder = train.parent / name
    args = Namespace(train=train, output_dir=folder, **dict(
        dict(timestamps=[], workers=1, examples=10, seed=42, limit=0, clips=False), **options))
    result = audit.run(args)
    assert json.loads((folder / "summary.json").read_text("utf-8")) == result
    samples = list(map(json.loads, (folder / "examples.jsonl").read_bytes().splitlines()))
    return result["counts"], samples


def test_real_time_and_eos_and_virtual_padding():
    r = row(["开头", None, None, "中文"], durations=[1, 3, 2, .25], opened=True, hints=[1, 2])
    original = deepcopy(r)
    _, c, flags, *_ = audit.evidence(r)
    assert r == original
    assert c["turns"] == 4 and c["hint_turns"] == 2 and c["mixed"] == 1
    assert c["audio_us"] == 6_250_000 and c["wait_us"] == 5_000_000
    assert flags["long_wait"] == (1, 3) and c["word_hit_turns"] == 0
    _, c, flags, *_ = audit.evidence(row(["开头", None, None], durations=[1, 4.6, .25]))
    assert c["wait"] == 2 and c["direct"] == 1 and c["turns"] == 3
    assert "long_wait" not in flags and c["wait_us"] == 4_850_000


def test_do_not_call_all_wait_a_long_speech_pause():
    for name, silent, expected in [
        ("/train/residual_20000/audio/xx.wav", True, "residual"),
        ("/silence/a.wav", True, "silence"), ("/audio/not-tagged.wav", False, "unmarked_wait")]:
        _, c, flags, *_ = audit.evidence(row([None, None], name, [8, 1], silent=silent))
        assert c["all_wait"] == 1 and expected in flags
        assert "long_wait" not in flags
    with pytest.raises(ValueError, match="silence_only"):
        audit.evidence(row(["有内容"], silent=True))


@pytest.mark.parametrize("text", ["好啊！", "嗯，我同意。", "呃逆", "那个地方", "It is like this.",
                                "um fünf Uhr", "The layer is 50 um thick.", "The album is out.", "uh-huh"])
def test_ambiguous_and_lexical_never_count_as_removal(text):
    _, c, flags, *_ = audit.evidence(row([text, "然后，明天。"]))
    assert not ({"pause_to_wait", "pause_in_text"} & flags.keys())
    assert not c["simulated_waits"]


def test_vocal_context_and_replies():
    _, c, flags, *_ = audit.evidence(row(["啊？", "嗯。", "哦！", "好啊。", "呃，我觉得行。", "I, um, agree."]))
    assert c["vocal_only_turns"] == 3
    assert c["events.pause_in_text"] == 2
    assert c["events.ambiguous"] == 3
    assert c["events.particle"] == 1 and flags["streak"] == (0, 3)
    assert not c["simulated_waits"]


def test_positions_never_equate_responses_particles_and_hesitations():
    r = row(["同意吗？", None, SPK_CHANGE+"嗯。", "好啊！", "啊，接下来讲解。", "呃逆", "哦哦，", "呃，开会。",
             "能来吗？"+SPK_CHANGE+"啊？", "明天呢？", "啊啊！", "哦，嗯，开始。"], hints=[1, 2])
    _, c, flags, *_ = audit.evidence(r)
    for char, positions in {"嗯": {"response": 1, "pause_boundary": 1},
                            "呃": {"other": 1, "pause_boundary": 1},
                            "啊": {"particle": 1, "pause_boundary": 1, "response": 2},
                            "哦": {"only": 1, "pause_boundary": 1}}.items():
        assert sum(v for k, v in c.items() if k.startswith(f"position.{char}.")) == sum(positions.values())
        for kind, n in positions.items():
            assert c[f"position.{char}.{kind}"] == n
    assert flags["response"] == (2, 3) and c["events.response"] == 3
    assert c["events.particle"] == 1 and c["events.pause_boundary"] == 3
    assert "pause_to_wait" not in flags


def test_new_wait_is_a_counterfactual_not_added_to_current_waits():
    parts = ["先说，", None, None, "呃，", None, None, "然后再讨论。"]
    # 后一句也可以含连接词，“然后”本身仍然保留。
    _, c, flags, *_ = audit.evidence(row(parts))
    assert c["wait"] == 4 and "long_wait" not in flags
    assert flags["pause_to_wait"] == (3, 4) and flags["new_long_wait"] == (1, 6)
    _, c, flags, *_ = audit.evidence(row(parts, hints=[4]))
    assert not c["simulated_waits"] and "new_long_wait" not in flags
    _, c, flags, *_ = audit.evidence(row(parts, durations=[1, 3, 2, 1, 3, 2, 1]))
    assert c["events.long_wait"] == 2 and "new_long_wait" not in flags


def test_repeats_reset_on_change_and_ignore_intervening_wait():
    _, c, flags, *_ = audit.evidence(row(["好的", None, "好的。", None, "好的!", "好的",
                                           "我知道，我知道，我知道，", SPK_CHANGE+"啊？"]))
    assert flags["repeat"] == (0, 5) and c["events.repeat"] == 1
    assert "loop" in flags and "switch_vocal" in flags
    assert "repeat" not in audit.evidence(row(["对", "对", SPK_CHANGE+"对", "对"]))[2]
    assert "repeat" not in audit.evidence(row(["对", "对", "对"+SPK_CHANGE+"对", "对"]))[2]
    assert "repeat" in audit.evidence(row(["对", "对对", "对，对，对"]))[2]
    assert "repeat" not in audit.evidence(row(["对", "对对", "你说得对，对，对"]))[2]


def test_direct_centred_control_never_counts_the_central_direct_as_recovery():
    for change in (True, False):
        name = "clean" if change else "control"
        for ok in (True, False):
            r = row(["好。", None, None, None, (SPK_CHANGE if change else "")+"下一个", None,
                     "明天" if ok else None, None])
            _, c, flags, *_ = audit.evidence(r)
            assert c["paired_" + name] == 1
            assert c[name+"_before_all"] == 1
            assert c[name+"_resume"] == int(ok)
            assert ("restart" in flags) == (change and ok)
            r["recast"]["events"].insert(0, dict(turn=3, kind="punctuation_deferred"))
            _, c, flags, *_ = audit.evidence(r)
            assert not c["paired_" + name]
            assert "defer_mismatch" not in flags


def test_history_must_not_be_treated_as_supervision():
    r = row(["好的", None, "呃，", "我知道"])
    r["history_intervention"] = dict(source_lang="ko", target_lang="zh", masked_turns=[3], recovery_turn=4)
    _, c, flags, identity, *_ = audit.evidence(r)
    assert c["masked"] == 1 and c["direct"] == 3
    assert identity is None and not c["word_hit_turns"]
    assert "pause_to_wait" not in flags


def test_switch_pairs_delay_and_long_commit():
    r = row(["开头", "啊？", None, SPK_CHANGE+"en", None, "and", "more"], deferred=[3])
    _, c, flags, *_ = audit.evidence(r)
    assert c["paired_before_only"] == 1 and c["paired_after_only"] == 0
    assert c["paired_before_wait"] == c["paired_after_wait"] == 1
    assert c["paired_before_defer"] == 1 and not c["paired_clean"]
    assert "defer_mismatch" not in flags and "boundary" in flags
    assert "boundary" not in audit.evidence(row(["开头", "啊？", None, SPK_CHANGE+"en", None, "and", "more"],
                                                durations=[1, 2, 1, 1, 1, 1, 1]))[2]
    assert "defer_mismatch" in audit.evidence(row(["开头", None, "你好"], deferred=[2]))[2]
    r = row(["开头", None, None, SPK_CHANGE+"word "*10], durations=[1, 2, 3, 1])
    _, c, flags, *_ = audit.evidence(r)
    assert flags["switch_after_wait"] == flags["burst"] == (1, 4)
    assert c["burst_with_switch"] == 1
    _, c, flags, *_ = audit.evidence(row(["明天"*10, None, "好", "明天去", None]))
    assert c["next_wait.long_han"] == c["next_wait.short_han"] == 1
    assert c["next.short_han"] == 2 and c["next.long_han"] == 1


def test_conflicts_normalize_only_label_differences_and_handle_invalid_lines(tmp_path):
    data = [row(["a", "bc"], hints=[2]), row(["ABC."], durations=[2]), b"{", b"",
            row([None, None]), row(["短"], "/other/session.wav"), row(["答复"], "/other/session.wav"),
            row(["一秒"], "/audio/session.wav"), row(["ok"], "/x/t.wav"), row(["ok"], "/x/t.wav")]
    data[-1]["messages"][0]["content"] = FOCUSED_SPEAKER_DIGITS
    path = save(tmp_path/"train.jsonl", data)
    before = path.read_bytes()
    stats, samples = execute(path)
    assert stats["lines"] == 10 and stats["invalid"] == 2 and stats["rows"] == 8
    assert stats["conflict"] == stats["different_text"] == stats["same_text_groups"] == 1
    assert stats["rows.old_prompt"] == 1
    assert sorted(s["line"] for s in samples if s["issue"] == "invalid") == [3, 4]
    conflict, = [s for s in samples if s["issue"] == "conflict"]
    assert conflict["line"] == 5 and conflict["other_line"] in (1, 2)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="已存在"):
        execute(path)
    assert not list(tmp_path.glob(".sft-audit-*"))


def example_stamp(path, mode="late", text="下午见", *, tts=False):
    parts = dict(late=[(0, 1800, text[:2]), (1800, 5400, text[2:])],
                 uncut=[(0, 5400, text)], gap=[(5100, 5400, text)],
                 other=[(0, 4600, text)], broken=[(2400, 0, text)])
    spans = [dict(start_ms=a, end_ms=b, text_plain=t, speaker="spk1", language="zh")
             for a, b, t in parts[mode]]
    stamp = dict(start_ms=spans[0]["start_ms"], end_ms=spans[-1]["end_ms"], text_plain=text, spans=spans)
    if tts:
        return dict(audio=str(path), timestamps=[stamp], term="foo")
    value = "<zh><spk1>" + text
    return dict(audios=[str(path)], messages=[dict(role="assistant", content=value)],
                output=json.dumps(dict(segments=[dict(source_text=value)])), timestamps=[stamp])


@pytest.mark.parametrize("mode", ["late", "uncut", "gap", "other"])
@pytest.mark.parametrize("tts", [True, False])
def test_optional_timestamps_and_fine_spans(mode, tts):
    r = row([None]*5 + ["下午见。"])
    stamp = example_stamp("/audio/session.wav", mode, tts=tts)
    assert audit.timing_findings(r, stamp)[0][2] == mode
    if mode == "late":
        stamp["timestamps"][0]["spans"] = []
        assert audit.timing_findings(r, stamp)[0][2] == "uncut"


def test_unaligned_text_cannot_trigger_timing_delay():
    r = row([None]*5 + ["下午见。"])
    stamp = example_stamp("/audio/session.wav", "late", "晚上见")
    _, _, kind, detail = audit.timing_findings(r, stamp)[0]
    assert kind == "other" and not detail["text_aligned"]


@pytest.mark.parametrize("term,other", [
    ("C++", "C"), ("C#", "C"), ("3.5", "35"), ("１２：３０", "1230"), ("กา", "ก่า"), ("क", "कि"),
])
def test_different_terms_and_combining_marks_never_match_as_same_transcript(term, other):
    assert audit.transcript_key(term) != audit.transcript_key(other)
    assert audit.transcript_key(term + "。") == audit.transcript_key(term + "! ")
    stamp = example_stamp("/audio/session.wav", text=term+"到了", tts=True)
    r = row([None]*5 + [other+"到了。"])
    _, _, case, detail = audit.timing_findings(r, stamp)[0]
    assert case == "other" and not detail["text_aligned"]


def test_summary_separates_unchecked_and_measured_zero(tmp_path):
    path = save(tmp_path/"train.jsonl", [row(["我同意。"])])
    execute(path)
    data = json.loads((tmp_path/"out"/"summary.json").read_text(encoding="utf-8"))
    assert data["checks"]["conflict"]["hits"] == 0
    assert data["checks"]["conflict"]["unit"] == "组"
    assert "late" not in data["checks"]
    execute(path, "with_ts", timestamps=[save(tmp_path/"ts.jsonl", [example_stamp("/audio/session.wav")])])
    new = json.loads((tmp_path/"with_ts"/"summary.json").read_text(encoding="utf-8"))
    assert new["checks"]["late"]["hits"] == 0


def test_spans_split_insidetoken_preserve_decimal_boundaries():
    assert audit.transcript_parts(["３", "", ".", "５。"]) == ["3", "", ".", "5"]
    stamp = example_stamp("/audio/session.wav", text="3.5到了", tts=True)
    r = row([None]*5 + ["3.5到了。"])
    assert audit.timing_findings(r, stamp)[0][2] == "late"


def test_time_link_rejects_ambiguous_paths_and_matches_tts(tmp_path):
    names = ["/audio/" + str(i) + ".wav" for i in range(7)]
    records = [row([None, "下午见"], name, [5, 1]) for name in names]
    main = [b"{", example_stamp(names[0]), example_stamp(names[1], "uncut"), example_stamp(names[3], "other"),
            example_stamp(names[4], "broken"), example_stamp(names[5]), example_stamp("/other/6.wav")]
    tts = [example_stamp(names[2], "gap", tts=True), example_stamp(names[5], tts=True)]
    stamps = [save(tmp_path/"main.jsonl", main), save(tmp_path/"terms.jsonl", tts)]
    counts, examples = execute(save(tmp_path/"train.jsonl", records), timestamps=stamps)
    assert counts["ts.matched"] == 5
    for key in ("late", "uncut", "gap", "other", "timing_error", "bad_path", "ambiguous", "missing"):
        assert counts["ts." + key] == 1
    case, = [sample for sample in examples if sample["issue"] == "late"]
    assert case["line"] == 1 and case["timing"]["timestamp_line"] == 2
    assert case["timing"]["units"][0]["text"] == "下午"
    assert case["timing"]["units"][0]["in_next"]


def test_parallel_matches_single_and_preserves_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "BLOCK", 2151)
    records = [row([None]*5+["下午见。"], str(tmp_path/f"{i}.wav")) for i in range(25)]
    records.insert(4, b"not json")
    train = save(tmp_path/"train.jsonl", records)
    times = save(tmp_path/"t.jsonl", [example_stamp(f"{i}.wav") for i in reversed(range(25))])
    c, samples = execute(train, "one", timestamps=[times], examples=3)
    c2, samples2 = execute(train, "two", workers=2, timestamps=[times], examples=3)
    assert c == c2 and samples == samples2
    assert c["ts.late"] == 25 and c["rows.long_wait"] == 25 and c["invalid"] == 1
    assert len([ex for ex in samples if ex["issue"] == "late"]) == 3
    for item in samples:
        if item["issue"] == "late":
            assert item["timing"]["timestamp_line"] == 26-int(Path(item["audio"]).stem)-1
    assert next(x for x in samples2 if x["issue"] == "invalid")["line"] == 5
    limited, _ = execute(train, "limited", limit=3)
    assert limited["lines"] == 3 and limited["rows"] == 3
    assert json.loads((tmp_path/"limited"/"summary.json").read_text("utf-8"))["partial"]


def test_clips_retain_context_and_escape_paths(tmp_path):
    pytest.importorskip("soundfile")
    wav = tmp_path/"short.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(16000*2*5))
    records = [row(["之前。", None, "呃，", None, "后面。"], wav), row(["啊？"], "/data/<script>bad.wav")]
    train = save(tmp_path/"train.jsonl", records)
    counts, samples = execute(train, clips=True)
    case, = [s for s in samples if s["issue"] == "pause_to_wait"]
    assert case["interval_s"] == [2, 3] and case["context_s"] == [0, 5]
    assert case["fillers"][0]["after"] == WAIT and case["turns"][2]["focus"]
    with wave.open(str(tmp_path/"out"/case["clip"]), "rb") as f:
        assert f.getnframes() == 5*16000
    assert counts["rows"] == 2 and any("clip_error" in s for s in samples)
    html = (tmp_path/"out"/"review.html").read_text("utf-8")
    assert html.count("<script>") == 1 and "<script>bad" not in html
    assert "&lt;script&gt;" in html and "<audio controls" in html and "sft-review.jsonl" in html
    assert "抽查 1 例" in html and "已扫描 2 行" in html
