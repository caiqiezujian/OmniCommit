"""Verify that a speaker audit exports the actual training target and its own source row."""
import json
from pathlib import Path
import sys
import wave

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
sys.path.insert(0, str(FOURTH / "Data-Scripts"))
import sample_switch_audit as audit
from fourth_asr.chunk_refs import decode_chunk_ref, encode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.training_prompt import SPEAKER_DIGITS


def write_wav(path, sample, seconds=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(sample.to_bytes(2, "little", signed=True) * (16000 * seconds))
    return path


def train_row(path, replies):
    messages = [{"role": "system", "content": SPEAKER_DIGITS}]
    for reply in replies:
        messages.extend([{"role": "user", "content": "<audio>"}, {"role": "assistant", "content": reply}])
    messages.extend([{"role": "user", "content": EOS}, {"role": "assistant", "content": WAIT}])
    return {"audios": [encode_chunk_ref(path, i, i + 1, 1) for i in range(len(replies))], "messages": messages}


def timestamp_row(path, tagged):
    return {"audios": [str(path)], "messages": [{"role": "assistant", "content": "".join(tagged)}],
            "output": {"segments": [{"source_text": part} for part in tagged]},
            "timestamps": [{"start_ms": i * 500, "end_ms": (i + 1) * 500, "source_text": part}
                           for i, part in enumerate(tagged)]}


def dump(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_shuffled_source_and_same_filename_keep_original_rows_and_full_text(tmp_path):
    a = write_wav(tmp_path / "a" / "同名.wav", 422)
    b = write_wav(tmp_path / "b" / "同名.wav", 550)
    target = "He said" + SPK_CHANGE + "可以。" + SPK_CHANGE + " Yes."
    first = train_row(a, [DIRECT + "He", WAIT, DIRECT + " said" + SPK_CHANGE + "可以。" + SPK_CHANGE + " Yes."])
    stamp_a = timestamp_row(a, ["<en><spk1>He said", "<zh><spk1>可以。", "<en><spk2> Yes."])
    # This is precisely the kind of bad training label the reviewer wants to see.
    second = train_row(b, [DIRECT + "试试", DIRECT + " OK.", WAIT])
    stamp_b = timestamp_row(b, ["<zh><spk1>试试", "<en><spk1> OK."])
    train_path = dump(tmp_path / "training.jsonl", [first, second])
    stamp_path = dump(tmp_path / "input-timestamps.jsonl", [stamp_b, stamp_a])
    out = tmp_path / "review"
    audit.run(train_path, stamp_path, out, count=2, seed=21)
    results = load(out / "review.jsonl")
    originals = load(out / "train.jsonl")
    timestamps = load(out / "timestamps.jsonl")
    assert len(results) == len(originals) == len(timestamps) == 2
    assert len({row["audio"] for row in results}) == 2
    for result, original, stamp in zip(results, originals, timestamps):
        path = Path(decode_chunk_ref(original["audios"][0])["path"])
        assert not Path(result["audio"]).is_absolute()
        assert (out / result["audio"]).read_bytes() == path.read_bytes()
        if path == a:
            assert (original, stamp) == (first, stamp_a)
            assert result["train_text"] == result["reference_text"] == target
        else:
            assert path == b
            assert (original, stamp) == (second, stamp_b)
            assert result["train_text"] == "试试 OK."
            assert result["reference_text"] == "试试" + SPK_CHANGE + " OK."


def test_seed_repeats_random_training_selection(tmp_path):
    paths = [write_wav(tmp_path / f"rec{i}.wav", 87 + i, seconds=1) for i in range(12)]
    train = dump(tmp_path / "train-input.jsonl", [train_row(p, [DIRECT + "yes"]) for p in paths])
    stamps = dump(tmp_path / "stamps.jsonl", [timestamp_row(p, ["<en><spk1>yes"]) for p in reversed(paths)])
    picks = []
    for seed, out in [(42, tmp_path / "one"), (42, tmp_path / "two"), (17, tmp_path / "three")]:
        audit.run(train, stamps, out, count=4, seed=seed)
        rows = load(out / "train.jsonl")
        chosen = {decode_chunk_ref(r["audios"][0])["path"] for r in rows}
        assert len(rows) == len(chosen) == 4
        picks.append(chosen)
    assert picks[0] == picks[1]
    assert picks[0] != picks[2]


def test_duplicate_switch_markers_and_all_wait_are_auditable(tmp_path):
    duplicate = write_wav(tmp_path / "double.wav", 12, seconds=1)
    silent = write_wav(tmp_path / "wait.wav", 0, seconds=1)
    bad_body = "Hello." + SPK_CHANGE + SPK_CHANGE + "你好。"
    train = dump(tmp_path / "training.jsonl", [train_row(duplicate, [DIRECT + bad_body]), train_row(silent, [WAIT])])
    stamped = dump(tmp_path / "stamped.jsonl", [timestamp_row(duplicate, ["<en><spk1>Hello.", "<zh><spk1>你好。"]),
                                                timestamp_row(silent, ["<zh><spk1>疑似漏字"])])
    out = tmp_path / "audit"
    audit.run(train, stamped, out, count=2, seed=2)
    rows = {r["train_text"]: r for r in load(out / "review.jsonl")}
    assert set(rows) == {bad_body, ""}
    assert rows[bad_body]["reference_text"] == "Hello." + SPK_CHANGE + "你好。"
    assert rows[""]["reference_text"] == "疑似漏字"


def test_incomplete_and_ambiguous_links_do_not_replace_reference_by_guess(tmp_path):
    paths = [write_wav(tmp_path / f"rec{i}.wav", 17 + i, seconds=1) for i in range(5)]
    missing_wav = tmp_path / "gone.wav"
    train = dump(tmp_path / "input.jsonl", [train_row(p, [DIRECT + p.stem]) for p in [*paths, missing_wav]])
    # Two usable files, one ambiguous timestamp path, two absent timestamp records, one absent WAV.
    stamps = dump(tmp_path / "stamps.jsonl",
                  [timestamp_row(p, ["<en><spk1>" + p.stem]) for p in (paths[0], paths[1], paths[2], missing_wav)]
                  + [timestamp_row(paths[2], ["<zh><spk2>冲突"])])
    out = tmp_path / "audit"
    audit.run(train, stamps, out, count=6, seed=13)
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["exported"] == 2
    assert {r["train_text"] for r in load(out / "review.jsonl")} == {paths[0].stem, paths[1].stem}
    assert len(load(out / "unmatched.jsonl")) == 4


def test_noisy_reference_lookup_preserves_wav_actually_used_for_training(tmp_path):
    clean = write_wav(tmp_path / "source" / "meeting.wav", 120, seconds=1)
    noisy = write_wav(tmp_path / "aug" / "acoustic_meeting.wav", 800, seconds=1)
    train = dump(tmp_path / "train-input.jsonl", [train_row(noisy, [DIRECT + "Hi."])])
    stamps = dump(tmp_path / "stamps.jsonl", [timestamp_row(clean, ["<en><spk1>Hi."])])
    strict = audit.run(train, stamps, tmp_path / "strict", count=1)
    assert strict["exported"] == 0
    out = tmp_path / "with-noise"
    audit.run(train, stamps, out, count=1, match_acoustic=True)
    row, = load(out / "review.jsonl")
    assert (out / row["audio"]).read_bytes() == noisy.read_bytes()
    assert row["timestamp_audio"] == str(clean)
    other_clean = write_wav(tmp_path / "other" / clean.name, 372, seconds=1)
    dump(stamps, [timestamp_row(p, ["<en><spk1>Hi."]) for p in (clean, other_clean)])
    ambiguous = audit.run(train, stamps, tmp_path / "two-clean-wavs", count=1, match_acoustic=True)
    assert ambiguous["exported"] == 0
    unmatched, = load(tmp_path / "two-clean-wavs" / "unmatched.jsonl")
    assert "ambiguous" in unmatched["reason"]


def test_equal_switch_counts_do_not_hide_misplaced_marker(tmp_path):
    source = write_wav(tmp_path / "same-count.wav", 103, seconds=1)
    train = dump(tmp_path / "train-input.jsonl", [train_row(source, [DIRECT + "好Yes" + SPK_CHANGE + "."])])
    stamps = dump(tmp_path / "stamps.jsonl", [timestamp_row(source, ["<zh><spk1>好", "<en><spk1>Yes."])])
    out = tmp_path / "audit"
    audit.run(train, stamps, out, count=1)
    row, = load(out / "review.jsonl")
    assert row["train_switch_count"] == row["reference_switch_count"] == 1
    assert row["switch_check"] == "position_mismatch"
