"""CPU-only checks for evidence, routing and one-second release decisions."""
from __future__ import annotations

from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import publish, screen_sft as s
from bc_realign.run import dump, load


def unit(text, a, b, lang="zh", speaker="spk1"):
    return dict(text=text, start_ms=a, end_ms=b, language=lang, speaker=speaker)


def record(name, units):
    marked, stamps, words, runs = [], [], [], []
    for i, u in enumerate(units, 1):
        lang, spk, body = u["language"], u["speaker"], u["text"]
        tagged = f"<{lang}><{spk}>{body}"
        marked.append(tagged)
        span = dict(u, text=tagged, text_plain=body)
        stamps.append(dict(span, index=i, source_text=tagged, spans=[span]))
        words.append([dict(text=body, start_ms=u["start_ms"], end_ms=u["end_ms"])])
        runs.append(dict(first_unit=i, unit_count=1, lang=lang, speaker=spk,
                         aligned_ms=[u["start_ms"], u["end_ms"]], local_asr=dict(text=body)))
    row = dict(id=name, audios=[name + ".wav"], timestamps=stamps,
               messages=[dict(role="assistant", content="".join(marked))],
               output=dict(segments=[dict(source_text=t) for t in marked]))
    ev = dict(audio=row["audios"], asr=dict(text="".join(u["text"] for u in units)),
              issues=[], words=words, runs=runs, duration_ms=stamps[-1]["end_ms"])
    return row, ev


@pytest.mark.parametrize("left,right,reason", [
    ("我们明天上午9点开会。", "明天上午9点开会。", "asr_start"),
    ("我们明天上午9点开会。", "我们明天上午9点", "asr_end"),
    ("我们明天上午9点开会。", "我们明天上午8点开会。", "asr_numbers"),
    ("费用是3.14元", "费用是314元", "asr_numbers"),
    ("明天不会去", "明天会去", "asr_body"),
    ("这次提前", "这次，提前。", None),
    ("It’s working.", " IT'S   working! ", None),
    ("الوقت", "الوقت؟", None),
    ("مرحبا", "مرحبا،", None),
    ("ข้าว", "ข่าว", "asr_body"),
    ("now here", "nowhere", "asr_spacing"),
    ("９点", "9点", None),
])
def test_comparison(left, right, reason):
    assert s.mismatch(left, right) == reason


def test_similar_transcripts_can_still_have_consequential_differences():
    from bc_realign.acoustic import evidence
    units = [dict(text="我们明天上午9点开会。", lang="zh")]
    for actual, score, problem in [("明天上午9点开会。", 0.8, "asr_start"),
                                   ("我们明天上午8点开会。", 0.9, "asr_numbers")]:
        result, error = evidence(units, ("Chinese", actual), 0.80, True)
        assert error is None and result["similarity"] == score
        assert s.mismatch(units[0]["text"], actual) == problem
    base = "在这里开会。" * 80
    assert "明天见" in s.excerpt(base + "明天见", base)["reference"]


def test_long_silence_is_not_delayed_speech_and_real_word_grid_is_respected():
    words = [[unit("我们", 520, 900), unit("今天", 1020, 1500), unit("去北京。", 1700, 2500)]]
    assert s.timing_issues([unit("我们今天去北京。", 520, 2500)], [], 2000, words) == {"held_word": 1}
    words[0][0]["end_ms"] = 1000
    assert "held_word" in s.timing_issues([unit("我们今天去北京。", 520, 2500)], [], 2000, words)
    words[0][0]["end_ms"] = 1001
    assert not s.timing_issues([unit("我们今天去北京。", 520, 2500)], [], 2000, words)
    assert not s.timing_issues([unit("我们今天", 520, 1500), unit("去北京。", 1700, 2500)], [], 2000)
    assert not s.timing_issues([unit("好的。", 0, 400), unit("继续。", 8500, 9250)], [], 2000)


def test_short_units_and_broken_terms_are_checked_at_release_boundaries():
    assert not s.timing_issues([unit("好的。", 0, 100), unit("再见。", 200, 1200)], [], 2000)
    assert not s.timing_issues([unit("把", 500, 770), unit("会议记录", 770, 999)], [], 2000)
    assert not s.timing_issues([unit("把", 600, 900), unit("会议记录", 960, 1490)], [], 2000)
    assert s.timing_issues([unit("把", 600, 900), unit("会议记录", 1000, 1490)], [], 2000) == {"orphan": 1}
    assert s.timing_issues([unit("把", 600, 900), unit("会议记录", 960, 1490)], [], 2000,
                           row={"synthesis": {}}) == {"orphan": 1}
    assert not s.timing_issues([unit("把", 600, 900), unit("会议记录", 960, 1490, speaker="spk2")], [], 2000)
    assert s.timing_issues([unit("Ascend ", 0, 990), unit("P2", 1000, 1400)], ["Ascend P2"], 2000) == {
        "split_term": 1}
    assert not s.timing_issues([unit("Ascend ", 0, 490), unit("P2", 500, 900)], ["Ascend P2"], 2000)
    assert s.timing_issues([unit("明天见", 0, 2500)], [], 2000) == {"long_span": 1}


def test_multiple_languages_compare_each_local_asr_without_overwriting():
    row, ev = record("zh-ko", [unit("明天下午。", 0, 900), unit("내일 만나요.", 1000, 2000, "ko", "spk2")])
    ev.update(global_role="reference", switches=[dict(left_run=1, right_run=2, gap_ms=100,
              probe_ms=[900, 1000], risk=False, strong=False)])
    original = dump(row)
    units = s.phrases(row)
    assert not s.check_evidence(units, ev)
    ev["asr"]["text"] = "明天下午。 내일 만나요."
    assert not s.check_evidence(units, ev)
    ev["asr"]["text"] = "明天下午。 내일만나요."
    assert not s.check_evidence(units, ev)
    ev["asr"] = dict(error="whole-recording ASR unavailable")
    assert not s.check_evidence(units, ev)
    ev["asr"]["text"] = "明天下午。내일 만나요."
    ev["runs"][1]["local_asr"]["text"] = "明天见。"
    assert s.check_evidence(units, ev)["asr_body"]["scope"] == "run_2"
    assert dump(row) == original
    ev["runs"][1]["speaker"] = "spk1"
    with pytest.raises(ValueError, match="归属"):
        s.check_evidence(units, ev)


def test_changing_speaker_alone_still_requires_global_asr():
    row, ev = record("zh-zh", [unit("明天下午。", 0, 900), unit("不行。", 1000, 2000, "zh", "spk2")])
    ev["asr"]["text"] = "明天下午。"
    assert s.check_evidence(s.phrases(row), ev)["asr_end"]["scope"] == "global"


@pytest.mark.parametrize("sequence", [
    [("zh", 250, 590), ("zh", 720, 1200), ("en", 1250, 1740), ("en", 1750, 2120)],
    [("zh", 100, 550), ("en", 650, 850), ("en", 930, 1150), ("en", 1250, 2190)],
    [("zh", 100, 700), ("en", 740, 990), ("en", 1020, 1700)],
    [("zh", 100, 700), ("en", 1000, 1450), ("en", 1470, 1990), ("en", 2010, 2550)],
    [("zh", 100, 700), ("zh", 1000, 1450), ("en", 1470, 1990), ("ko", 2010, 2550), ("ko", 3010, 3710)],
    [("zh", 100, 180), ("en", 200, 410), ("ko", 500, 800), ("ko", 810, 1000), ("en", 1100, 1230)],
    [("zh", 200, 700), ("en", 750, 1010), ("en", 2000, 2300)],
    [("zh", 200, 700), ("en", 1000, 1300), ("ru", 5020, 6000)],
])
def test_projection_matches_production_1s_across_language_and_speaker_switches(sequence):
    import recast_1s as rc
    from fourth_asr.timestamped_source import Unit
    units = [unit(f"word{i}", a, b, lang, "spk1" if lang == "zh" else "spk2")
             for i, (lang, a, b) in enumerate(sequence)]
    src = [Unit(u["start_ms"], u["end_ms"], ((u["language"], u["speaker"], u["text"]),)) for u in units]
    row = rc.build_sft_row(src, Path("example.wav"), src[-1].end_ms * 16, 16000, 1000, "normalized",
                           protocol=rc.POLICY, release_completed=True, open_end=True)
    replies = row["messages"][2::2]
    switches = rc.defer_switches(src, replies, language_only=True)
    rc.defer_short_speech(src, replies, switches, ())
    expected = [next(i for i, reply in enumerate(replies, 1) if u["text"] in reply["content"]) for u in units]
    assert expected == s.release_turns(units)


def test_deferred_determiner_is_not_an_isolated_word_and_terms_do_not_split():
    seq = [unit("对。", 0, 500), unit("the ", 1000, 1900, "en", "spk2"),
           unit("answer", 1930, 2210, "en", "spk2")]
    assert not s.timing_issues(seq, [], 2000)
    seq[1]["text"], seq[2]["text"] = "re", "search"
    assert not s.timing_issues(seq, [], 2000)
    assert s.timing_issues(seq[1:], [], 2000) == {"split_term": 1}


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@pytest.fixture
def source(tmp_path):
    abc, prep, aligned = [tmp_path / root for root in ("abc", "prep", "aligned")]
    for root in (abc, prep, aligned):
        root.mkdir()
    index = ["line\tgrade\tgrade_line\treasons\n"]
    mapping, records, statuses, audits = [], {g: [] for g in "ABC"}, [], []
    for line, grade in enumerate("CABBACA", 1):
        pos = len(records[grade])+1
        index.append(f"{line}\t{grade}\t{pos}\t\n")
        row, ev = record(str(line), [unit("我们明天上午9点开会。", 100, 2300 if line == 7 else 1800)])
        if grade != "A":
            bg = f"mixed/{line}.wav" if line in (1, 3) else None
            mapping.append(dump(dict(line=line, original_line=line+10, grade=grade, grade_line=pos,
                                     clean_audio=row["audios"][0], background_audio=bg)))
            if bg:
                row["_bc_audio"] = dict(original_line=line+10, background_audio=bg)
                ev["original_line"] = line+10
            if line == 3:
                ev["asr"]["text"] = "明天上午9点开会。"
            if line == 4:
                ev = dict(issues=["text_mismatch"])
            statuses.append(dict(grade=grade, grade_line=pos, ok=not ev["issues"],
                                 sha256=hashlib.sha256(dump(row)).hexdigest()))
            audits.append(dict(ev, grade=grade, grade_line=pos))
        records[grade].append(dump(row))
    for grade in "ABC":
        ((abc if grade == "A" else aligned) / f"{grade}.jsonl").write_bytes(b"".join(records[grade]))
    (abc / "index.tsv").write_text("".join(index), encoding="utf-8")
    (prep / "audio_map.jsonl").write_bytes(b"".join(mapping))
    digest = hashlib.sha256(b"".join(mapping)).hexdigest()
    (prep / "summary.json").write_bytes(dump(dict(abc=str(abc), audio_map_sha256=digest,
                                                 counts={k: len(v) for k, v in records.items()})))
    for path, data in (("status.jsonl", statuses), ("word_timestamps.jsonl", audits)):
        (aligned / path).write_bytes(b"".join(dump(item) for item in sorted(data, key=lambda it: it["grade"])))
    (aligned / "summary.json").write_bytes(dump(dict(partial=False, segment=dict(mode="precut"),
             status_sha256=hashlib.sha256((aligned / "status.jsonl").read_bytes()).hexdigest(),
             audio_map_sha256=digest)))
    return abc, prep, aligned


def test_strict_separate_and_original_modes_are_lossless(source, tmp_path):
    original = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for mode in ("strict", "with_a", "original"):
        out = tmp_path / mode
        if mode == "strict":
            s.main([*map(str, source), str(out), "--workers", "2"])
        elif mode == "with_a":
            publish.publish(*source, out, 1, screen=partial(s.screen, include_a=True))
        else:
            publish.publish(*source, out, 1)
        stats = load(out / "summary.json")
        good = read(out / "timestamped.jsonl")
        assert [r["id"] for r in good] == {"strict": ["1", "6"], "with_a": ["1", "2", "5", "6"],
                                            "original": ["1", "2", "3", "5", "6", "7"]}[mode]
        assert good[0]["audios"] == ["mixed/1.wav"]
        assert stats["pending_rows"] == 1
        assert [r["id"] for r in read(out / "pending.jsonl")] == ["4"]
        if mode != "original":
            review = read(out / "review.jsonl")
            assert [r["id"] for r in review] == ["3", "7"]
            assert review[0]["audios"] == ["mixed/3.wav"]
            reasons = read(out / "review_reasons.jsonl")
            assert [item["line"] for item in reasons] == [3, 7]
            assert [item["audio"] for item in reasons] == [r["audios"][0] for r in review]
            assert stats["reasons"] == {"asr_start": 1, "long_span": 1}
            assert stats["review_rows"] == 2
            assert stats["structural_only_rows"] == (2 if mode == "strict" else 0)
            assert sum(stats[k + "_rows"] for k in ("timestamped", "pending", "structural_only", "review")) == 7
        else:
            assert not (out / "review.jsonl").exists()
    assert all(path.read_bytes() == data for path, data in original.items())


@pytest.mark.parametrize("error", ["wrong_word", "wrong_path", "wrong_position", "wrong_status",
                                    "truncated", "extra", "wrong_clock", "not_precut"])
def test_unpaired_evidence_stops_the_run_without_leaving_results(source, tmp_path, error):
    directory = source[2]
    evidence = directory / "word_timestamps.jsonl"
    ev = read(evidence)
    if error == "wrong_word":
        ev[0]["words"][0][0]["text"] = "错了"
    elif error == "wrong_path":
        ev[0]["audio"] = ["stale.wav"]
    elif error == "wrong_position":
        ev[0]["grade_line"] = 2
    elif error == "wrong_status":
        ev[1]["issues"] = []
    elif error == "truncated":
        ev.pop()
    elif error == "extra":
        ev += ev[:1]
    elif error == "wrong_clock":
        ev[0]["words"][0][0]["end_ms"] += 1
    elif error == "not_precut":
        meta = directory / "summary.json"
        meta.write_bytes(dump(dict(load(meta), segment={})))
    evidence.write_bytes(b"".join(map(dump, ev)))
    output = tmp_path / "bad_result"
    with pytest.raises(ValueError):
        publish.publish(*source, output, 1, screen=s.screen)
    assert not output.exists()
    assert not list(tmp_path.glob(".bc_publish_*"))
