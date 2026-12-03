"""Check the Fourth mixed-duration SFT file against the original training supervision."""
import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from fourth_asr.chunk_refs import PREFIX, decode_chunk_ref, encode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT, get_protocol
from fourth_asr.sft_checks import validate_row
from fourth_asr.training_audio import chunk_wav_bytes
from mix_chunk_lengths import mix_dataset


def training_row(path, replies, *, tail=1., open_end=False, silence=False):
    n = len(replies)
    messages = [{"role": "system", "content": get_protocol("speaker").system_prompt("normalized")}]
    refs, events = [], []
    for turn, reply in enumerate(replies, 1):
        seconds = tail if turn == n else 1.
        refs.append(encode_chunk_ref(path, turn - 1, turn - 1 + seconds, max(.5, seconds)))
        messages.extend([{"role": "user", "content": "<audio>"}, {"role": "assistant", "content": reply}])
        if SPK_CHANGE in reply:
            events.append({"turn": turn, "kind": "speaker_change"})
    if silence:
        events.insert(0, {"turn": 1, "kind": "silence_only"})
    if not open_end:
        messages.extend([{"role": "user", "content": EOS}, {"role": "assistant", "content": WAIT}])
    events.append({"turn": n, "kind": "annotation_end" if open_end else "audio_end"})
    meta = dict(source_audio=str(path), events=events, chunk_ms=1000, merged_units=0)
    if open_end:
        used = round(16000 * (n - 1 + tail))
        meta.update(supervised_frames=used, source_frames=used + 4000, terminal_period_removed=True)
    return {"audios": refs, "messages": messages, "recast": meta}


def write_train(path, rows, protocol="speaker"):
    # Preserve representation as well as content for rows outside the sample.
    raw = [b"  " + json.dumps(row, ensure_ascii=True).encode("ascii") + b" \r\n" for row in rows]
    path.write_bytes(b"".join(raw))
    Path(str(path) + ".tokens.txt").write_bytes(("\n".join(get_protocol(protocol).tokens) + "\n").encode())
    return raw


@pytest.mark.parametrize("left,right,merged", [
    (WAIT, WAIT, WAIT),
    (WAIT, DIRECT + " Hello", DIRECT + " Hello"),
    (DIRECT + "好", WAIT, DIRECT + "好"),
    (DIRECT + "好" + SPK_CHANGE + " Sure.", DIRECT + SPK_CHANGE + "好的",
     DIRECT + "好" + SPK_CHANGE + " Sure." + SPK_CHANGE + "好的"),
])
def test_merged_audio_actions_events_and_open_tail(tmp_path, left, right, merged):
    wav = tmp_path / "source.wav"
    pcm = np.arange(40000, dtype=np.int16)
    sf.write(wav, pcm, 16000, subtype="PCM_16")
    before = training_row(wav, [left, right, DIRECT + " done"], tail=.25, open_end=True)
    events = before["recast"]["events"]
    events.extend([{"turn": 1, "kind": "punctuation_deferred"}, {"turn": 2, "kind": "switch_deferred"}])
    events.sort(key=lambda event: event["turn"])
    validate_row(before, decode=True)
    short = training_row(tmp_path / "short.wav", [WAIT, WAIT], tail=.25)
    source, out = tmp_path / "train.jsonl", tmp_path / "mixed.jsonl"
    # One of seven recordings is selectable. Its only possible long block is [0, 2].
    original = write_train(source, [short] * 3 + [before] + [short] * 3)
    mix_dataset(source, out, seed=17)
    output = out.read_bytes().splitlines(keepends=True)
    assert len(output) == len(original) and output[:3] + output[4:] == original[:3] + original[4:]
    after = json.loads(output[3])
    assert after["messages"] == [before["messages"][0], before["messages"][1],
                                 {"role": "assistant", "content": merged}, *before["messages"][-2:]]
    assert after["audios"][-1] == before["audios"][-1]
    assert decode_chunk_ref(after["audios"][0]) == dict(path=str(wav), start=0, end=2., input_seconds=2.)
    assert after["recast"]["supervised_frames"] == 36000 and after["recast"]["source_frames"] == 40000
    assert after["recast"]["terminal_period_removed"]
    expected = [(1, "switch_deferred"), (2, "annotation_end")]
    if SPK_CHANGE in merged:
        expected.append((1, "speaker_change"))
    assert sorted((e["turn"], e["kind"]) for e in after["recast"]["events"]) == sorted(expected)
    validate_row(after, decode=True)
    actual, sr = sf.read(io.BytesIO(chunk_wav_bytes(after["audios"][0])), dtype="float32")
    assert sr == 16000
    np.testing.assert_array_equal(actual, pcm[:32000].astype("float32") / 32768)


def test_random15_is_exact_reproducible_and_preserves_each_reference(tmp_path):
    source = tmp_path / "train.jsonl"
    replies = [WAIT, DIRECT + "First", DIRECT + " word.", DIRECT + SPK_CHANGE + " 嗯。", WAIT] * 6
    rows = [training_row(tmp_path / f"{i}.wav", replies) for i in range(93)]
    original = write_train(source, rows)
    selections = []
    long_groups_per_row = []
    group_sizes = set()
    for run, seed in enumerate((71, 71, 72)):
        output = tmp_path / f"out-{run}.jsonl"
        mix_dataset(source, output, seed=seed)
        raw = output.read_bytes().splitlines(keepends=True)
        assert len(raw) == 93
        changed = {i for i, (a, b) in enumerate(zip(original, raw)) if a != b}
        assert len(changed) == 13
        selections.append(changed)
        for i in changed:
            row = json.loads(raw[i])
            validate_row(row)
            assert len(row["audios"]) < len(replies)
            n_long = 0
            for ref, reply in zip(row["audios"], row["messages"][2::2]):
                data = decode_chunk_ref(ref)
                start, end = int(data["start"]), int(data["end"])
                assert data == dict(start=start, end=end, input_seconds=end-start, path=str(tmp_path / f"{i}.wav"))
                assert 1 <= end - start <= 5
                group_sizes.add(end - start)
                n_long += end - start > 1
                body = "".join(old[len(DIRECT):] for old in replies[start:end] if old != WAIT)
                assert reply["content"] == (DIRECT + body if body else WAIT)
            assert row["messages"][-2:] == rows[i]["messages"][-2:]
            long_groups_per_row.append(n_long)
        assert Path(str(output) + ".tokens.txt").read_bytes().splitlines() == list(
            token.encode() for token in get_protocol("speaker").tokens)
    assert max(long_groups_per_row) >= 2
    assert group_sizes == {1, 2, 3, 4, 5}
    assert selections[0] == selections[1] and selections[0] != selections[2]
    assert (tmp_path / "out-0.jsonl").read_bytes() == (tmp_path / "out-1.jsonl").read_bytes()
    assert source.read_bytes() == b"".join(original)


@pytest.mark.parametrize("with_metadata", [True, False])
def test_all_wait_and_eos_on_legacy_and_current_silence(tmp_path, with_metadata):
    source, out = tmp_path / "source.jsonl", tmp_path / "mixed.jsonl"
    row = training_row(tmp_path / "silence.wav", [WAIT, WAIT], silence=True)
    if not with_metadata:
        row.pop("recast")
    short = training_row(tmp_path / "short.wav", [WAIT])
    write_train(source, [row] + [short] * 19)
    mix_dataset(source, out, seed=13)
    mixed = json.loads(out.read_bytes().splitlines()[0])
    assert len(mixed["audios"]) == 1
    assert [m["content"] for m in mixed["messages"][1:]] == ["<audio>", WAIT, EOS, WAIT]
    if with_metadata:
        assert mixed["recast"]["events"] == [{"turn": 1, "kind": "silence_only"}, {"turn": 1, "kind": "audio_end"}]
    validate_row(mixed)


@pytest.mark.parametrize("name", ["plain", "explicit"])
def test_legacy_protocol_and_source_file_guards(tmp_path, name):
    source, out, wav = tmp_path / "source.jsonl", tmp_path / "mixed.jsonl", tmp_path / "voice.wav"
    sf.write(wav, np.zeros(32000, dtype=np.int16), 16000, subtype="PCM_16")
    profile = get_protocol(name)
    row = training_row(wav, [profile.prefix + " We", profile.prefix + " agree."])
    guards = dict(audio_size_bytes=wav.stat().st_size, audio_mtime_ns=wav.stat().st_mtime_ns)
    for i, value in enumerate(row["audios"]):
        data = dict(decode_chunk_ref(value), **guards)
        row["audios"][i] = PREFIX + base64.urlsafe_b64encode(json.dumps(data).encode()).decode()
    short = training_row(tmp_path / "short.wav", [WAIT])
    for record in (short, row):
        record.pop("recast")
        record["messages"][0]["content"] = profile.system_prompt()
    write_train(source, [short] * 6 + [row], protocol=name)
    mix_dataset(source, out, seed=17)
    mixed = json.loads(out.read_bytes().splitlines()[-1])
    assert mixed["messages"][0] == row["messages"][0]
    assert mixed["messages"][2]["content"] == profile.prefix + " We agree."
    data = decode_chunk_ref(mixed["audios"][0])
    assert all(data[k] == v for k, v in guards.items())
    validate_row(mixed, set(profile.tokens), decode=True)
