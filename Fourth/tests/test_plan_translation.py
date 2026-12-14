"""Plan translation on the final SFT rows. No audio, model or remote service is required."""
from collections import Counter
import json
from pathlib import Path
import random
import sys

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
sys.path.insert(0, str(FOURTH / "Data-Scripts"))
import plan_translation as planner
from fourth_asr.chunk_refs import encode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.training_prompt import SPEAKER_DIGITS


def train(path, replies, *, widths=None, deferred=(), open_end=False):
    messages = [{"role": "system", "content": SPEAKER_DIGITS}]
    refs, events = [], []
    start = 0
    for turn, reply in enumerate(replies, 1):
        duration = widths[turn - 1] if widths else 1
        refs.append(encode_chunk_ref(path, start, start + duration, duration))
        start += duration
        messages.extend([{"role": "user", "content": "<audio>"}, {"role": "assistant", "content": reply}])
        if turn in deferred:
            events.append({"turn": turn, "kind": "switch_deferred"})
        if SPK_CHANGE in reply:
            events.append({"turn": turn, "kind": "speaker_change"})
    meta = dict(source_audio=str(path), chunk_ms=1000, merged_units=0, events=events)
    if open_end:
        meta.update(source_frames=start * 16000 + 500, supervised_frames=start * 16000, terminal_period_removed=True)
    else:
        messages.extend([{"role": "user", "content": EOS}, {"role": "assistant", "content": WAIT}])
    events.append({"turn": len(refs), "kind": "annotation_end" if open_end else "audio_end"})
    return dict(audios=refs, messages=messages, recast=meta)


def stamps(path, *parts):
    times, tagged = [], []
    speaker = 1
    for i, (language, body) in enumerate(parts):
        if i and language != parts[i - 1][0]:
            speaker += 1
        text = f"<{language}><spk{speaker}>{body}"
        tagged.append(text)
        times.append(dict(index=i + 1, start_ms=i * 1000, end_ms=(i + 1) * 1000, source_text=text,
                          language=language, speaker=f"spk{speaker}", languages=[language]))
    return dict(audios=[str(path)], timestamps=times,
                messages=[dict(role="system", content="Supported tags include <ar>, <th>."),
                          dict(role="assistant", content="\n".join(tagged))],
                output=json.dumps({"segments": [dict(source_text=t, action="DIRECT") for t in tagged]}))


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def test_final_turns_not_stamp_indices_or_seconds(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    # Only Korean has a subsequent same-language DIRECT. Its onset was deferred from turn 2
    # to 3, and the next three seconds have been mixed into a single supervised turn.
    first = train(a, [DIRECT + "请介绍一下。", WAIT, DIRECT + SPK_CHANGE + "안녕하세요.",
                      DIRECT + "저는 민수입니다.반갑습니다."], widths=[1, 1, 1, 3], deferred=[2])
    stamp_a = stamps(a, ("zh", "请介绍一下。"), ("ko", "안녕하세요."), ("ko", "저는 민수입니다."),
                     ("ko", "반갑습니다."))
    # The same surface form belongs to two different languages. A first-match search
    # for the second "OK." would use English instead of French.
    second = train(b, [DIRECT + "OK.", DIRECT + SPK_CHANGE + "OK.", DIRECT + "Bonjour"])
    stamp_b = stamps(b, ("en", "OK."), ("fr", "OK."), ("fr", "Bonjour"))
    training = write(tmp_path / "train.jsonl", [first, second])
    timestamps = write(tmp_path / "stamps.jsonl", [stamp_b, stamp_a])
    original = training.read_bytes(), timestamps.read_bytes()
    out = tmp_path / "plans"
    planner.run(training, timestamps, out, percent=100)
    assert (training.read_bytes(), timestamps.read_bytes()) == original
    plans = lines(out / "plan.jsonl")
    sampled = lines(out / "sampled_train.jsonl")
    assert len(plans) == len(sampled) == 2
    for plan, row in zip(plans, sampled):
        i = plan["train_line"]
        assert row == [first, second][i - 1]
        assert plan["timestamp_line"] == 3 - i
        assert Path(plan["source_audio"]) == [a, b][i - 1]
        assert plan["source_lang"] != plan["target_lang"]
    p, q = sorted(plans, key=lambda x: x["train_line"])
    assert (p["source_lang"], p["translation_turns"], p["texts"], p["recovery_turn"]) == (
        "ko", [3], ["안녕하세요."], 4)
    assert p["speaker_change_turns"] == [3]
    assert p["recovery_text"] == "저는 민수입니다.반갑습니다."
    assert (q["source_lang"], q["translation_turns"], q["texts"], q["recovery_turn"]) == (
        "fr", [2], ["OK."], 3)


def test_only_unique_noisy_links_and_aligned_training_rows_can_be_selected(tmp_path):
    clean = tmp_path / "clean"
    names = ["unique", "duplicate", "missing", "mismatch", "only_one", "ar", "th", "hidden", "tail"]
    paths = [clean / f"{name}.wav" for name in names]
    replies = [DIRECT + "明天", DIRECT + "见面。"]
    noisy = tmp_path / "noise" / "acoustic_unique.wav"
    ambiguous = tmp_path / "noise" / "acoustic_duplicate.wav"
    rows = [train(noisy, replies), train(ambiguous, replies), train(paths[2], replies),
            train(paths[3], [DIRECT + "后天", replies[1]]), train(paths[4], [DIRECT + "明天见面。"])]
    refs = [stamps(p, ("zh", "明天"), ("zh", "见面。")) for p in paths[:5] if p != paths[2]]
    refs.append(stamps(tmp_path / "elsewhere" / "duplicate.wav", ("zh", "明天"), ("zh", "见面。")))
    # These rows have two useful Chinese turns but another language disqualifies the whole row.
    for p, language, text in [(paths[5], "ar", "مرحبا"), (paths[6], "th", "สวัสดี")]:
        rows.append(train(p, replies + [DIRECT + SPK_CHANGE + text]))
        refs.append(stamps(p, ("zh", "明天"), ("zh", "见面。"), (language, text)))
    rows.append(train(paths[7], replies))
    nested = stamps(paths[7], ("zh", "明天"), ("zh", "见面。"))
    nested["timestamps"][0]["spans"] = [dict(language="th_TH", speaker="spk1", text_plain="明天")]
    refs.append(nested)
    rows.append(train(paths[8], [DIRECT + "明天", DIRECT + "见面"], open_end=True))
    refs.append(stamps(paths[8], ("zh", "明天"), ("zh", "见面。")))
    out = tmp_path / "plans"
    planner.run(write(tmp_path / "train.jsonl", rows), write(tmp_path / "stamps.jsonl", refs), out, percent=100)
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["eligible"] == stats["selected"] == 2
    assert sum(stats["skipped"].values()) == 7
    assert len(lines(out / "skipped.jsonl")) == 7
    plans = {p["train_line"]: p for p in lines(out / "plan.jsonl")}
    assert set(plans) == {1, 9}
    assert Path(plans[1]["source_audio"]) == noisy
    assert plans[1]["timestamp_line"] == 1
    assert plans[9]["texts"] == ["明天"]


def test_sampling_uses_eligible_sft_rows_and_keeps_original_utterances(tmp_path):
    paths = [tmp_path / f"rec{i}.wav" for i in range(30)]
    rows = [train(p, [DIRECT + "你好", DIRECT + "早上好"]) for p in paths]
    rows.extend(train(tmp_path / f"no_match{i}.wav", [DIRECT + "你好", DIRECT + "早上好"]) for i in range(10))
    training = write(tmp_path / "train.jsonl", rows)
    source = write(tmp_path / "timestamps.jsonl", [stamps(p, ("zh", "你好"), ("zh", "早上好")) for p in paths])
    results = []
    for i, seed in enumerate([24, 24, 57]):
        out = tmp_path / f"plans{i}"
        planner.run(training, source, out, seed=seed)
        stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
        plans, sampled = lines(out / "plan.jsonl"), lines(out / "sampled_train.jsonl")
        assert stats["eligible"] == 30
        assert stats["selected"] == len(sampled) == len(plans) == 5  # 30 * 15% = 4.5
        assert len({p["train_line"] for p in plans}) == 5
        assert sampled == [rows[p["train_line"] - 1] for p in plans]
        results.append(plans)
    assert results[0] == results[1]
    assert {p["train_line"] for p in results[0]} != {p["train_line"] for p in results[2]}


def test_mixed_direct_is_not_translated_and_wait_is_not_a_recovery_target(tmp_path):
    path = tmp_path / "mixed.wav"
    row = train(path, [DIRECT + "你好。" + SPK_CHANGE + "네.", DIRECT + "안녕하세요.", WAIT,
                       DIRECT + "반갑습니다."])
    ref = stamps(path, ("zh", "你好。"), ("ko", "네."), ("ko", "안녕하세요."), ("ko", "반갑습니다."))
    out = tmp_path / "plans"
    planner.run(write(tmp_path / "train.jsonl", [row]), write(tmp_path / "stamps.jsonl", [ref]),
                out, percent=100)
    plan, = lines(out / "plan.jsonl")
    assert plan["translation_turns"] == [2]
    assert plan["texts"] == ["안녕하세요."]
    assert plan["recovery_turn"] == 4
    assert lines(out / "sampled_train.jsonl") == [row]


def test_direction_weights_and_allowed_languages():
    rng = random.Random(87)
    other = {"ja", "ko", "ru", "th", "ar", "es", "pt"}
    directions = {"zh": ("en", "ru", {"fr", "de", "ja"}), "en": ("zh", "ru", {"fr", "de", "ja"})}
    for source in ("zh", "en", "ko", "ja", "ru", "fr", "es", "pt"):
        first, second, rest = directions.get(source, ("zh", "en", other - {source}))
        counts = Counter(planner.target_language(source, rng) for _ in range(10000))
        assert set(counts) == {first, second} | rest
        assert all(4300 < counts[target] < 4700 for target in (first, second))
        assert 850 < sum(counts[k] for k in rest) < 1150


def test_multi_turn_plan_never_translates_wait_or_its_own_recovery():
    replies = [planner.Reply(turn, text, "ko", turn == 3)
               for turn, text in [(3, "안녕"), (5, "제 이름은"), (6, "민수입니다."), (9, "반갑습니다.")]]
    rng = random.Random(42)
    lengths = set()
    for _ in range(100):
        plan = planner.plan_window(replies, rng)
        turns = plan["translation_turns"]
        lengths.add(len(turns))
        start = [r.turn for r in replies].index(turns[0])
        window = replies[start:start + len(turns) + 1]
        assert turns + [plan["recovery_turn"]] == [r.turn for r in window]
        assert plan["texts"] + [plan["recovery_text"]] == [r.text for r in window]
    assert lengths == {1, 2, 3}


def test_inherited_language_relative_paths_and_decimal_across_directs(tmp_path):
    root = tmp_path / "recordings"
    path = root / "lecture.wav"
    parts = ["<en><spk1>The value is 3.", "14 seconds.", " Again."]
    original = {"audios": ["lecture.wav"], "timestamps": [{"index": n} for n in (2, 1, 3)],
                "messages": [{"role": "assistant", "content": "\n".join(parts)}],
                "output": json.dumps({"segments": [{"source_text": t} for t in parts]})}
    good = train(path, [DIRECT + "The value is 3.", DIRECT + "14 seconds.", DIRECT + " Again."])
    good.pop("recast")
    bad = train(path, [DIRECT + "The value is 3", DIRECT + "14 seconds.", DIRECT + " Again."])
    out = tmp_path / "out"
    planner.run(write(tmp_path / "train.jsonl", [good, bad]), write(tmp_path / "t.jsonl", [original]),
                out, audio_root=root, percent=100)
    assert lines(out / "sampled_train.jsonl") == [good]
    assert lines(out / "skipped.jsonl")[0]["reason"] == "text_mismatch"


def test_bad_links_and_conflicts_do_not_contaminate_other_samples(tmp_path):
    a, b = tmp_path / "one.wav", tmp_path / "two.wav"
    first = train(a, [DIRECT + "Hello", DIRECT + " again."])
    second = train(b, [DIRECT + "Bonjour", DIRECT + " encore."])
    refs = [stamps(a, ("en", "Hello"), ("en", " again.")), stamps(b, ("fr", "Bonjour"), ("fr", " encore."))]
    first["audios"][1] = second["audios"][1]
    refs[1]["timestamps"][0]["language"] = "en"
    training = write(tmp_path / "train.jsonl", [first, second])
    with training.open("ab") as f:
        f.write(b"{}{}\n")
    manifest = write(tmp_path / "t.jsonl", refs)
    out = tmp_path / "result"
    stats = planner.run(training, manifest, out)
    assert not lines(out / "plan.jsonl")
    assert stats["skipped"] == {"source_audio_conflict": 1, "language_conflict": 1, "invalid_record": 1}
    assert [r["train_line"] for r in lines(out / "skipped.jsonl")] == [1, 2, 3]
    with pytest.raises(FileExistsError):
        planner.run(training, manifest, out)


def test_forbidden_metadata_and_changing_language_cannot_supply_recovery(tmp_path):
    path = tmp_path / "meeting.wav"
    row = train(path, [DIRECT + "你好", WAIT, DIRECT + SPK_CHANGE + "Hello"])
    ref = stamps(path, ("zh", "你好"), ("en", "Hello"))
    other = tmp_path / "hidden.wav"
    other_ref = stamps(other, ("en", "Hello"), ("en", " again"))
    other_ref["messages"][-1]["content_original"] = "<AR-EG><spk1>Hello again"
    results = planner.run(write(tmp_path / "train.jsonl", [row, train(other, [DIRECT + "Hello", DIRECT + " again"])]),
                          write(tmp_path / "stamps.jsonl", [ref, other_ref]), tmp_path / "plans", percent=100)
    assert results["skipped"] == {"contains_ar_or_th": 1, "no_same_language_recovery": 1}
