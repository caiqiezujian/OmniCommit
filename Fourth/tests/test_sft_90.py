"""The raw holdout precedes span-based recasting and never enters train.1000ms.jsonl."""
from pathlib import Path
import json
import os
import subprocess
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from split_sft_gspo import select_groups, split
from recast_1s import main as recast
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import read_tokens, validate_row


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_reproducible_raw_partition_preserves_source_lines(tmp_path):
    source = tmp_path / "timestamped.jsonl"
    lines = []
    for i in range(150):
        audio = "./same.wav" if i == 1 else str(tmp_path / "same.wav") if i == 4 else f"{i}.wav"
        lines.append(json.dumps(dict(audios=[audio], other={"idx": i, "s": "汉字"}), ensure_ascii=False).encode())
    lines.insert(13, b"  ")
    raw = b"\xef\xbb\xbf" + b"\r\n".join(lines)
    source.write_bytes(raw)
    outputs = [tmp_path / f"split{workers}" for workers in [1, 2]]
    for workers, out in enumerate(outputs, 1):
        report = split(source, out, workers=workers, seed=4)
        assert (report["input_rows"], report["gspo_rows"], report["sft_rows"]) == (150, 15, 135)
        assert report["repeated_rows"] == 1
        all_lines = []
        for tag, count in (("sft", 135), ("gspo", 15)):
            picked = list(map(int, (out / (tag + ".lines.txt")).read_bytes().splitlines()))
            assert picked == sorted(picked) and len(picked) == count
            assert (out / (tag + ".jsonl")).read_bytes() == b"".join(lines[i-1]+b"\n" for i in picked)
            assert (2 in picked) == (5 in picked)
            all_lines.extend(picked)
        assert sorted(all_lines) == [i for i in range(1, 152) if i != 14]
        with pytest.raises(FileExistsError):
            split(source, out, workers=workers)
    assert source.read_bytes() == raw
    for path in outputs[0].iterdir():
        assert path.read_bytes() == (outputs[1] / path.name).read_bytes()


def test_duplicate_groups():
    for seed in range(10):
        chosen = select_groups([3, 2, 2, 6], 4, seed)
        assert chosen == bytearray([0, 1, 1, 0])
    with pytest.raises(ValueError, match="无法精确"):
        select_groups([2, 2, 2], 1, 7)


def test_bad_json_is_located_without_partial_split(tmp_path):
    source = tmp_path / "timestamped.jsonl"
    source.write_bytes(b'{"audios":["a.wav"]}\n\n{}{}\n')
    with pytest.raises(ValueError, match="第 3 行"):
        split(source, tmp_path / "bad", workers=1)
    assert not (tmp_path / "bad").exists()


def sample(source, i):
    filename = f"meeting-{i}.wav"
    with wave.open(str(source / filename), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(16000 * 2 * 5))
    zh = "<zh><spk1>几点？<zh><spk2>九点。"
    texts = [zh, "<ko><spk2>오전 ", "<ko><spk2>아홉 시요.", "<ko><spk3>네."]
    stamps = [dict(start_ms=0, end_ms=1900, spans=[
        dict(start_ms=0, end_ms=750, language="zh", speaker="spk1", text_plain="几点？"),
        dict(start_ms=1000, end_ms=1840, language="zh", speaker="spk2", text_plain="九点。")]),
        dict(start_ms=2050, end_ms=2900), dict(start_ms=3090, end_ms=3990, spans=[]),
        dict(start_ms=4020, end_ms=4600, spans=None)]
    return dict(audios=[filename], messages=[dict(role="assistant", content="".join(texts))],
                output=dict(segments=[dict(source_text=text) for text in texts]), timestamps=stamps)


def test_sft_recast_uses_only_retained_rows(tmp_path):
    source = tmp_path / "timestamped.jsonl"
    source.write_bytes(b"".join(json.dumps(sample(tmp_path, i)).encode() + b"\n" for i in range(10)))
    folder = tmp_path / "partitions"
    report = split(source, folder, workers=1)
    out = tmp_path / "train"
    assert recast([str(folder / "sft.jsonl"), "--audio-root", report["audio_root"],
                   "--output-dir", str(out), "--workers", "2"]) == 0
    train = out / "train.1000ms.jsonl"
    data = rows(train)
    inventory = read_tokens(Path(str(train) + ".tokens.txt"))
    assert len(data) == 9 and len(rows(folder / "gspo.jsonl")) == 1
    assert len(rows(out / "rejected.jsonl")) == 0
    for row, raw in zip(data, rows(folder / "sft.jsonl")):
        validate_row(row, inventory, decode=True)
        assert Path(row["recast"]["source_audio"]).name == raw["audios"][0]
        assert "history_intervention" not in row
        assert [m["content"] for m in row["messages"][2:12:2]] == [
            DIRECT + "几点？", DIRECT + SPK_CHANGE + "九点。", WAIT,
            DIRECT + SPK_CHANGE + "오전 아홉 시요.", DIRECT + SPK_CHANGE + "네."]


@pytest.mark.skipif(os.name == "nt", reason="Linux server shell entrypoint")
def test_shell_recast_existing_subset_without_another_split(tmp_path):
    source = tmp_path / "90pct.jsonl"
    source.write_bytes(json.dumps(sample(tmp_path, 1)).encode() + b"\n")
    out = tmp_path / "SFT"
    env = dict(os.environ, WORKERS="1", WORK_DIR=str(out), TIMESTAMPS=str(tmp_path / "absent"))
    env.pop("AUDIO_ROOT", None)
    subprocess.run(["bash", str(FOURTH / "run_sft_1s.sh"), "recast", str(source)], env=env, check=True)
    assert len(rows(out / "recast/train.1000ms.jsonl")) == 1
    assert not (out / "split").exists()
