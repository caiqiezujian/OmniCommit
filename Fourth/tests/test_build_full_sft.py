"""全量主集、单人术语和旧残差通过同一个命令写入可训练的 SFT 文件。"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS


def wav(path, frames):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(2 * frames))


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_full_sft_appends_residuals_without_replacing_originals(tmp_path):
    base, terms = tmp_path / "main.jsonl", tmp_path / "terms.jsonl"
    original = tmp_path / "meeting.wav"
    wav(original, 4 * 16000)
    texts = ["<zh><spk1>几点？<zh><spk2>九点。", "<ko><spk2>오전 ", "<ko><spk2>아홉 시요."]
    write_rows(base, dict(
        audios=[str(original)], messages=[dict(role="assistant", content="".join(texts))],
        output=dict(segments=[dict(source_text=text) for text in texts]),
        timestamps=[
            dict(start_ms=0, end_ms=1900, spans=[
                dict(start_ms=0, end_ms=750, language="zh", speaker="spk1", text_plain="几点？"),
                dict(start_ms=1000, end_ms=1840, language="zh", speaker="spk2", text_plain="九点。")]),
            dict(start_ms=2050, end_ms=2900), dict(start_ms=3090, end_ms=3990)]))

    wav(tmp_path / "term.wav", 2 * 16000)
    write_rows(terms, {"术语": "Ascend P2", "句子": "请核对 Ascend P2 的标签。", "audio": "term.wav",
                       "text": "请核对\n Ascend P2 的标签。", "timestamps": [
                           dict(index=1, start_ms=10, end_ms=800, text="请核对"),
                           dict(index=2, start_ms=1050, end_ms=1900, text=" Ascend P2 的标签。")]})

    # 一个来源仍在主集，另一个已不存在且需复核。旧行号和旧残差路径都不再可靠。
    residual = tmp_path / "residual_20000"
    audio = residual / "audio"
    audio.mkdir(parents=True)
    wav(audio / "a.wav", 16000)
    wav(audio / "b.wav", 36000)
    write_rows(residual / "manifest.jsonl",
               dict(source=str(original), file="a.wav", residual_audio="/old/a.wav",
                    train_line=1, needs_review=False),
               dict(source="/old/gone.wav", file="b.wav", residual_audio="/old/b.wav",
                    train_line=9100, needs_review=True))

    out = tmp_path / "full"
    subprocess.run([sys.executable, FOURTH / "Data-Scripts" / "build_full_sft.py",
                    base, terms, residual, "--output-dir", out, "--workers", "2"],
                   cwd=tmp_path, check=True, timeout=60)
    raw = (out / "train.jsonl").read_bytes().splitlines()
    turns = [json.loads(line) for line in (out / "turns.jsonl").read_bytes().splitlines()]
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["kept"] == len(raw) == len(turns) == 4
    assert summary["rejected"] == 0
    assert (summary["tail_policy"], summary["continuation_gap_ms"]) == ("short-open", 300)
    for key in ("main", "terms"):
        stats = summary["sources"][key]["stats"]
        assert stats["open_ended_rows"] == stats["terminal_periods_removed"] == 1
    assert [summary["sources"][key]["kept"] for key in ("main", "terms", "residual")] == [1, 1, 2]
    assert [t["source"] for t in turns] == ["main", "terms", "residual", "residual"]
    assert [t["timestamp_line"] for t in turns] == [1, 1, None, None]
    assert [t["train_sha256"] for t in turns] == [hashlib.sha256(line).hexdigest() for line in raw]
    tokens = read_tokens(out / "train.jsonl.tokens.txt")
    rows = [json.loads(line) for line in raw]
    for row in rows:
        assert row["messages"][0]["content"] == FOCUSED_SPEAKER_DIGITS
        validate_row(row, tokens, decode=True)
    assert [Path(row["recast"]["source_audio"]) for row in rows] == [
        original, tmp_path / "term.wav", audio / "a.wav", audio / "b.wav"]
    replies = [[m["content"] for m in row["messages"][2::2]] for row in rows]
    assert replies[0] == [DIRECT + "几点？", DIRECT + SPK_CHANGE + "九点。", WAIT,
                          DIRECT + SPK_CHANGE + "오전 아홉 시요"]
    assert replies[1] == [DIRECT + "请核对", DIRECT + " Ascend P2 的标签"]
    assert [row["recast"]["events"][-1]["kind"] for row in rows] == [
        "annotation_end", "annotation_end", "audio_end", "audio_end"]
    assert [row["recast"]["supervised_frames"] for row in rows[:2]] == [3990 * 16, 1900 * 16]
    # 包括不足一秒的尾块和最终 end_of_audio 的 WAIT。
    assert replies[2:] == [[WAIT] * 2, [WAIT] * 4]


def test_raw_residual_folder_keeps_same_names_and_prechecks_bad_audio(tmp_path):
    base, terms = tmp_path / "base.jsonl", tmp_path / "terms.jsonl"
    wav(tmp_path / "original.wav", 16000)
    text = "<zh><spk1>你好。"
    row = dict(audios=["original.wav"], messages=[dict(role="assistant", content=text)],
               output=dict(segments=[dict(source_text=text)]), timestamps=[dict(start_ms=0, end_ms=900)])
    write_rows(base, row, row)
    write_rows(terms, {"术语": "P2", "句子": "核对 P2", "audio": "original.wav",
                       "timestamps": [dict(start_ms=0, end_ms=900, text="核对 P2")]})
    residual, out = tmp_path / "wavs", tmp_path / "out"
    (residual / "nested").mkdir(parents=True)
    wav(residual / "same.WAV", 1000)
    other = residual / "nested" / "same.WAV"
    other.write_bytes(b"not a wav")
    cmd = [sys.executable, FOURTH / "Data-Scripts" / "build_full_sft.py", base, terms,
           residual, "--output-dir", out, "--workers", "1"]
    assert subprocess.run(cmd, timeout=30).returncode != 0
    assert not out.exists()
    wav(other, 8000)
    subprocess.run(cmd, check=True, timeout=30)
    data = (out / "train.jsonl").read_bytes()
    paths = [Path(json.loads(raw)["recast"]["source_audio"]) for raw in data.splitlines()]
    assert paths[:3] == [tmp_path / "original.wav"] * 3
    assert paths[3:] == [other, residual / "same.WAV"]
    assert subprocess.run(cmd, timeout=30).returncode != 0
    assert (out / "train.jsonl").read_bytes() == data
