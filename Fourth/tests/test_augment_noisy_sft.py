"""Exercise audio matching, open supervision and the real Fourth training reader."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import pytest
import soundfile as sf

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from augment_noisy_sft import augment
from fourth_asr.chunk_refs import decode_chunk_ref, encode_chunk_ref
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol
from fourth_asr.recast import build_sft_row
from fourth_asr.sft_checks import main as check_sft, validate_row
from fourth_asr.training_audio import chunk_wav_bytes
from recast_1s import main as recast


def wav(path, frames, rate=16000, level=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        stream.writeframes(level.to_bytes(2, "little", signed=True) * frames)
    return path


def silent_row(path):
    return build_sft_row([], path, 16000, 16000, 1000, "normalized",
                         protocol=get_protocol("speaker"), silence_only=True)


def test_recast_to_combined_to_training_reader(tmp_path):
    clean = wav(tmp_path / "clean" / "会议.wav", 40000)
    texts = ["<zh><spk1>请稍等。", "<en><spk2> One moment."]
    raw = tmp_path / "timestamped.jsonl"
    raw.write_text(json.dumps({
        "audios": [str(clean)], "messages": [{"role": "assistant", "content": "".join(texts)}],
        "output": {"segments": [{"source_text": t} for t in texts]},
        "timestamps": [{"start_ms": 50, "end_ms": 420}, {"start_ms": 2010, "end_ms": 2250}],
    }), encoding="utf-8")
    assert recast([str(raw), "--output-dir", str(tmp_path / "built"), "--tail-policy", "short-open"]) == 0
    train = tmp_path / "built" / "train.1000ms.jsonl"
    unmatched = silent_row(wav(tmp_path / "B.wav", 16000))
    original = train.read_bytes() + json.dumps(unmatched).encode()  # Last row has no newline.
    train.write_bytes(original)
    noise = tmp_path / "noise"
    variant = wav(noise / "room" / "zh" / "acoustic_会议.wav", 40000, level=8192)
    wav(noise / "wrong-duration" / variant.name, 37600)  # Still covers the 2.25 s supervised prefix.
    wav(noise / "acoustic_C.wav", 16000)

    output = tmp_path / "output" / "combined.jsonl"
    stats = augment(train, noise, output)
    assert (stats["原训练行"], stats["新增训练行"], stats["未匹配文件"], stats["音频不可用或时长不符"]) == (2, 1, 1, 1)
    assert train.read_bytes() == original
    assert output.read_bytes().startswith(original + b"\n")
    a, b, noisy = [json.loads(line) for line in output.read_bytes().splitlines()]
    assert b == unmatched
    assert a["messages"] == noisy["messages"]
    assert [m["content"] for m in noisy["messages"] if m["role"] == "assistant"] == [
        DIRECT + "请稍等。", WAIT, DIRECT + SPK_CHANGE + " One moment",
    ]
    assert noisy["recast"] == dict(a["recast"], source_audio=str(variant))
    original_refs = [decode_chunk_ref(r) for r in a["audios"]]
    assert [decode_chunk_ref(r) for r in noisy["audios"]] == [dict(r, path=str(variant)) for r in original_refs]
    assert [(r["end"], r["input_seconds"]) for r in original_refs] == [(1, 1), (2, 1), (2.25, .5)]
    assert not sf.read(io.BytesIO(chunk_wav_bytes(a["audios"][0])))[0].any()
    last, rate = sf.read(io.BytesIO(chunk_wav_bytes(noisy["audios"][-1])))
    assert rate == 16000 and (last[:4000] == .25).all() and not last[4000:].any()
    assert Path(str(output) + ".tokens.txt").read_bytes() == Path(str(train) + ".tokens.txt").read_bytes()
    assert check_sft([str(output), "--decode"]) == 0
    again = tmp_path / "again.jsonl"
    assert augment(output, noise, again)["新增训练行"] == 0
    assert again.read_bytes() == output.read_bytes()


def test_directory_disambiguation_multiple_variants_and_rows(tmp_path):
    train, noise, out = tmp_path / "train.jsonl", tmp_path / "noise", tmp_path / "out.jsonl"
    zh = silent_row(tmp_path / "clean" / "zh" / "audios" / "same.wav")
    en = silent_row(tmp_path / "clean" / "en" / "audios" / "same.wav")
    second_zh = silent_row(tmp_path / "clean" / "zh" / "audios" / "same.wav")
    second_zh["messages"][2]["content"] = DIRECT + "另一份转录"
    second_zh["recast"]["events"] = [{"turn": 1, "kind": "audio_end"}]
    rows = [zh, en, second_zh]
    train.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    v1 = wav(noise / "v1" / "zh" / "audios" / "acoustic_same.wav", 16000)
    v2 = wav(noise / "v2" / "zh" / "audios" / "acoustic_same.wav", 16000)
    wav(noise / "flat" / "audios" / v1.name, 16000)
    wav(noise / "same.wav", 16000)  # No acoustic_ prefix.
    stats = augment(train, noise, out)
    data = [json.loads(line) for line in out.read_bytes().splitlines()]
    assert data[:3] == rows
    assert [(r["messages"], r["recast"]["source_audio"]) for r in data[3:]] == [
        (origin["messages"], str(path)) for origin in (zh, second_zh) for path in (v1, v2)]
    assert stats["原音频重名无法区分"] == 1 and stats["带前缀文件"] == 3
    assert Path(str(out) + ".tokens.txt").read_text().splitlines() == list(get_protocol("speaker").tokens)
    for row in data[3:]:
        validate_row(row, decode=True)

    # Adding one more supervision for an already augmented WAV must still work.
    partial = tmp_path / "partial.jsonl"
    partial.write_text("\n".join(map(json.dumps, rows + data[3:4])), encoding="utf-8")
    assert augment(partial, noise, tmp_path / "filled.jsonl")["新增训练行"] == 3


@pytest.mark.parametrize("legacy", [False, True])
def test_open_prefix_on_another_sample_grid_with_clean_file_offline(tmp_path, legacy):
    train, noise, out = tmp_path / "train.jsonl", tmp_path / "noise", tmp_path / "out.jsonl"
    src = tmp_path / "offline" / "A.wav"
    end = 26461 / 22050
    row = {
        "audios": [encode_chunk_ref(src, 0, 1, 1), encode_chunk_ref(src, 1, end, .5)],
        "messages": [{"role": "system", "content": get_protocol("speaker").system_prompt("normalized")},
                     {"role": "user", "content": "<audio>"}, {"role": "assistant", "content": WAIT},
                     {"role": "user", "content": "<audio>"}, {"role": "assistant", "content": DIRECT + "文字"}],
        "recast": {"source_audio": str(src), "chunk_ms": 1000, "merged_units": 0,
                   "events": [{"turn": 2, "kind": "annotation_end"}]},
    }
    if not legacy:
        row["recast"].update(source_frames=33075, supervised_frames=26461)
    train.write_text(json.dumps(row), encoding="utf-8")
    wav(noise / "acoustic_A.wav", 24000)
    stats = augment(train, noise, out)
    clone = json.loads(out.read_bytes().splitlines()[1])
    assert stats["旧行仅核对监督区间"] == int(legacy)
    assert clone["recast"]["source_frames"] == 24000
    assert clone["recast"]["supervised_frames"] == round(end * 16000)
    assert decode_chunk_ref(clone["audios"][-1])["end"] == round(end * 16000) / 16000
    assert clone["messages"] == row["messages"]
    validate_row(clone, decode=True)


def test_parameter_only_entry_with_legacy_refs_and_no_recast(tmp_path):
    train, noise, out = tmp_path / "train.jsonl", tmp_path / "noise", tmp_path / "out.jsonl"
    clean = wav(tmp_path / "clean.wav", 16000)
    row = silent_row(clean)
    del row["recast"]
    raw = b"\xef\xbb\xbf" + json.dumps(row).encode() + b"\r\n"
    train.write_bytes(raw)
    new_audio = wav(noise / "nested" / "acoustic_clean.wav", 16000)
    script = FOURTH / "Data-Scripts" / "augment_noisy_sft.py"
    # Simulate setting the three paths at the top of the deployed script.
    configured = script.read_text(encoding="utf-8").splitlines()
    settings = dict(INPUT_JSONL=train, NOISY_AUDIO_DIR=noise, OUTPUT_JSONL=out)
    for i, line in enumerate(configured):
        key = line.partition(" = ")[0]
        if key in settings:
            configured[i] = f"{key} = Path({str(settings[key])!r})"
    standalone = tmp_path / "augment_noisy_sft.py"
    standalone.write_text("\n".join(configured), encoding="utf-8")
    subprocess.run([sys.executable, str(standalone)], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(FOURTH), PYTHONUTF8="1"), check=True, capture_output=True)
    assert out.read_bytes().startswith(raw)
    clone = json.loads(out.read_bytes().splitlines()[1])
    assert "recast" not in clone and clone["messages"] == row["messages"]
    assert decode_chunk_ref(clone["audios"][0])["path"] == str(new_audio)
    assert check_sft([str(out), "--decode"]) == 0


def test_failed_build_leaves_previous_dataset_and_input_intact(tmp_path):
    train, noise, out = tmp_path / "train.jsonl", tmp_path / "noise", tmp_path / "out.jsonl"
    noise.mkdir()
    original = json.dumps(silent_row(tmp_path / "clean.wav")).encode("utf-8") + b"\n{broken"
    train.write_bytes(original)
    out.write_bytes(b"previous dataset")
    with pytest.raises(ValueError, match="第 2 行"):
        augment(train, noise, out)
    assert out.read_bytes() == b"previous dataset" and train.read_bytes() == original
    with pytest.raises(ValueError, match="不能是输入"):
        augment(train, noise, train)
