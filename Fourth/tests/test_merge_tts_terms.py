"""用真实的全量 build 结果检查两批单人术语交替更新。"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
SCRIPTS = FOURTH / "Data-Scripts"
sys.path.insert(0, str(FOURTH))
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS


def wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(3 * 32000))


def write(path, rows):
    path.write_bytes(b"\n".join(json.dumps(r, ensure_ascii=False).encode() for r in rows))


def read(path):
    return [json.loads(raw) for raw in path.read_bytes().splitlines()]


def item(directory, term, index, *, new=False, parts=None):
    path = directory / "audio" / f"term_{index:08d}.wav"
    wav(path)
    chunks = parts or [(0, 1300, f"{term} 的第{index}条录音。")]
    text = "".join(s for _, _, s in chunks)
    split = "\n".join(s for _, _, s in chunks)
    stamps = [dict(index=i, start_ms=a, end_ms=b, text=s, source_text=s, text_plain=s)
              for i, (a, b, s) in enumerate(chunks, 1)]
    row = dict(audio=str(path.relative_to(directory)), timestamps=stamps)
    if new:
        row.update(term=term, id=index, text=text, split_text=split)
    else:
        row.update(术语=term, 句子=text, text=split)
    return row


def build(root, *, reuse=False):
    old, new = root / "TTS-terms-2/timestamped.jsonl", root / "entity_yb_tts/timestamped.jsonl"
    batch1 = [item(old.parent, k, i) for i, k in enumerate(["1+8+N", "SPDT", "SPDT", "spdt"], 1)]
    batch2 = [item(new.parent, " SPDT ", i, new=True) for i in range(1, 4)]
    batch2.append(item(new.parent, "Ascend P2", 4, new=True, parts=[
        (0, 720, "我们把。"), (900, 1690, "型号 Ascend"), (1740, 2600, " P2 的标签。")]))
    write(old, batch1)
    write(new, batch2)
    # 主集也可能说到 SPDT。配套索引可进一步保护共用相同路径的主集行。
    path = old.parent / batch1[1]["audio"] if reuse else root / "main/term_00000002.wav"
    if not reuse:
        wav(path)
    text = "<zh><spk1>SPDT 也会出现在会议里。"
    write(root / "base.jsonl", [
        dict(audios=[str(path)], messages=[dict(role="assistant", content=text)],
             output=dict(segments=[dict(source_text=text)]), timestamps=[dict(start_ms=0, end_ms=1200)])])
    wav(root / "residual/term_00000002.wav")
    subprocess.run([sys.executable, SCRIPTS / "build_full_sft.py", root / "base.jsonl", old,
                    root / "residual", "--output-dir", root / "build", "--workers", "1"],
                   cwd=root, check=True, timeout=30)
    return root / "build/train.jsonl", old, new


def merge(inputs, output, *, workers=1, ok=True):
    result = subprocess.run([sys.executable, SCRIPTS / "merge_tts_terms.py", *inputs, "--output", output,
                             "--workers", str(workers)], cwd=inputs[0].parent, capture_output=True, timeout=60)
    assert (result.returncode == 0) == ok, result.stderr


def test_whole_term_replacement_with_index(tmp_path):
    inputs = build(tmp_path, reuse=True)
    train, old, new = inputs
    snapshots = {p: p.read_bytes() for p in (*inputs, train.with_name("turns.jsonl"))}
    out = tmp_path / "my_run/train.jsonl"
    merge(inputs, out, workers=2)
    assert all(p.read_bytes() == original for p, original in snapshots.items())
    original = train.read_bytes().splitlines()
    lines = out.read_bytes().splitlines()
    rows = read(out)
    index = read(out.with_name("turns.jsonl"))
    assert len(index) == len(lines) == 6 - 2 + 4
    assert lines[:3] == [original[0], original[1], original[4]]
    assert lines[-1] == original[-1]
    assert [entry["source"] for entry in index] == ["main"] + ["terms"] * 6 + ["residual"]
    assert [entry["term"] for entry in index[3:7]] == ["SPDT"] * 3 + ["Ascend P2"]
    assert [entry["source_line"] for entry in index[3:7]] == [1, 2, 3, 4]
    assert [r["recast"]["source_audio"] for r in rows[3:7]] == [
        str(new.parent / row["audio"]) for row in read(new)]
    tokens = read_tokens(str(out) + ".tokens.txt")
    assert tokens == read_tokens(out.with_name("token.txt"))
    for raw, row, meta in zip(lines, rows, index):
        assert meta["train_sha256"] == hashlib.sha256(raw).hexdigest()
        assert row["messages"][0]["content"] == FOCUSED_SPEAKER_DIGITS
        assert all(SPK_CHANGE not in m["content"] for m in row["messages"][2::2])
        validate_row(row, tokens, decode=True)
    assert [m["content"] for m in rows[6]["messages"][2::2]] == [
        DIRECT+"我们把", WAIT, DIRECT+"型号 Ascend P2 的标签"]
    assert rows[6]["recast"]["merged_units"] == 1
    summary = json.loads(Path(str(out) + ".merge.json").read_bytes())
    assert (summary["first_only_terms"], summary["shared_terms"], summary["second_only_terms"]) == (2, 1, 1)
    assert (summary["removed_old_rows"], summary["added_rows"], summary["output_rows"]) == (2, 4, 8)
    merge(inputs, out, ok=False)
    assert out.read_bytes().splitlines() == lines


def test_just_three_inputs_no_index_or_original_wav(tmp_path):
    train, old, new = build(tmp_path)
    standalone = tmp_path / "standalone.jsonl"
    standalone.write_bytes(train.read_bytes().rstrip(b"\n"))
    # 更新训练集不读取旧 WAV，文件名相同的主集与去人声行仍须保留。
    (old.parent / "audio/term_00000002.wav").unlink()
    out = tmp_path / "custom.jsonl"
    merge((standalone, old, new), out)
    previous = standalone.read_bytes().splitlines()
    lines = out.read_bytes().splitlines()
    assert lines[:4] == [previous[i] for i in (0, 1, 4, 5)]
    assert len(lines) == 8
    assert not out.with_name("turns.jsonl").exists()
    assert not Path(str(out)+".turns.jsonl").exists()
    for row in read(out)[4:]:
        validate_row(row, read_tokens(str(out)+".tokens.txt"), decode=True)


def test_custom_output_in_original_directory(tmp_path):
    inputs = build(tmp_path)
    train, old, new = inputs
    index = train.with_name("turns.jsonl")
    snapshot = index.read_bytes()
    out = train.with_name("another.jsonl")
    merge(inputs, out)
    assert index.read_bytes() == snapshot
    assert len(read(Path(str(out)+".turns.jsonl"))) == len(read(out)) == 8


@pytest.mark.parametrize("damage", ["split_text", "missing_wav", "wrong_first", "wrong_index", "input_as_output"])
def test_invalid_source_never_replaces_old_data(tmp_path, damage):
    inputs = build(tmp_path)
    train, old, new = inputs
    original = train.read_bytes()
    out = tmp_path / "invalid/train.jsonl"
    if damage == "split_text":
        rows = read(new)
        rows[-1]["split_text"] = "改错版本。"
        write(new, rows)
    elif damage == "missing_wav":
        (new.parent / "audio/term_00000001.wav").unlink()
    elif damage == "wrong_first":
        rows = read(old)
        rows[1]["audio"] = "wrong/term_00000002.wav"
        write(old, rows)
    elif damage == "wrong_index":
        path = train.with_name("turns.jsonl")
        write(path, read(path)[1:])
    else:
        out = train
    merge(inputs, out, ok=False)
    assert train.read_bytes() == original
    if damage != "input_as_output":
        assert not out.exists()
        assert not out.with_name("turns.jsonl").exists()
        assert not Path(str(out) + ".tokens.txt").exists()
