"""CPU acceptance: the actual 90/10 split, workers, first observation and GSPO scoring."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "Fourth" / "Data-Scripts"))
from split_sft_gspo import split
import prepare_data
import train_gspo
from asr_gspo.online import ASRStreamHooks, score_batch
from asr_gspo.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS, SPEAKER_DIGITS


def raw_row(name):
    texts = ["<zh><spk1>几点开会？", "<ko><spk1>아홉 시요.", "<zh><spk2>好。"]
    return dict(audios=[name], messages=[dict(role="assistant", content="".join(texts))],
                output={"segments": [{"source_text": text} for text in texts]},
                timestamps=[dict(start_ms=a, end_ms=b) for a, b in
                            [(0, 810), (1080, 1900), (3080, 3800)]])


def prepare(path, dest, workers=1):
    prepare_data.main([str(path), "--from-split", "--workers", str(workers),
                       "--output", str(dest / "train.jsonl"), "--rejects", str(dest / "rejects.jsonl"),
                       "--summary", str(dest / "summary.json")])


def test_real_split_parallel_build_and_online_rollouts(tmp_path):
    raw = tmp_path / "timestamped.jsonl"
    with raw.open("w", encoding="utf-8") as stream:
        for i in range(50):
            name = f"{i}.wav"
            with wave.open(str(tmp_path / name), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(32000 * 5 + 3200))
            print(json.dumps(raw_row(name), ensure_ascii=False), file=stream)
    folder = tmp_path / "split"
    split(raw, folder, workers=1)
    path = folder / "gspo.jsonl"
    original = path.read_bytes()
    dest = tmp_path / "prepared"
    prepare(path, dest, workers=2)
    prepare(path, tmp_path / "serial")
    train = dest / "train.jsonl"
    assert train.read_bytes() == (tmp_path / "serial/train.jsonl").read_bytes()
    assert path.read_bytes() == original
    report = json.loads((dest / "summary.json").read_bytes())
    assert (report["kept"], report["rejected"], report["timing"]["language_changes"]) == (5, 0, 10)
    assert report["timing"]["fallback_segments"] == 15
    row = json.loads(train.read_bytes().splitlines()[0])
    task = json.loads(row["asr_task"])
    assert task["timestamp_line"] == int((folder / "gspo.lines.txt").read_text().splitlines()[0])
    assert task["gspo_line"] == 1 and task["chunks"][-1]["input_seconds"] == .5
    assert row["messages"][0]["content"] == FOCUSED_SPEAKER_DIGITS
    args = ["-", str(train), "-", "--require-span-first", "--gpu-ids", "0,1,2,3", "--check-data"]
    assert train_gspo.main(args) == 0
    scheduler = ASRStreamHooks()
    scheduler.max_turns = 65

    def trajectory(replies):
        request = SimpleNamespace(messages=row["messages"], audios=row["audios"], images=[], videos=[],
                                  data_dict={"asr_task": row["asr_task"]})
        asyncio.run(scheduler.on_trajectory_start([request]))
        assert "reference_text" not in json.dumps(request.data_dict)
        assert len(request.audios) == 1
        for i, reply in enumerate(replies + [WAIT], 1):
            assert len(request.audios) == min(i, 6)
            assert request.messages[-1]["content"] == (EOS if i == 7 else "<audio>")
            choice = SimpleNamespace(token_ids=[7], logprobs={"content": [{"logprob": -.1}]},
                                     message=SimpleNamespace(content=reply), finish_reason="stop")
            request.messages.append(dict(role="assistant", content=reply))
            result = asyncio.run(scheduler.on_turn_end(request, choice, i))
            if not result["done"]:
                scheduler.step(request, choice, i)
        assert result["done"]
        return result["rollout_infos"]

    a, b, c = DIRECT + "几点开会？", SPK_CHANGE + "아홉 시요.", SPK_CHANGE + "好。"
    infos = [trajectory(out) for out in (
        [a, DIRECT + b, WAIT, DIRECT + c, WAIT, WAIT],
        [a, WAIT, DIRECT + b, DIRECT + c, WAIT, WAIT],
        [WAIT] * 5 + [a + b + c],
        [a, DIRECT + SPK_CHANGE + "九点。", WAIT, DIRECT + c, WAIT, WAIT],
        [WAIT] * 6)]
    scores = score_batch([WAIT] * len(infos), [row["asr_task"]] * len(infos), infos,
                         mode="quality_latency", log_dir=tmp_path)
    assert scores[0] == scores[1] == 1 > scores[2] > scores[3] > scores[4]
    logged = json.loads(next(tmp_path.glob("rollouts-*.jsonl")).read_bytes().splitlines()[0])
    assert logged["timestamp_line"] == task["timestamp_line"]
    row["messages"][0]["content"] = SPEAKER_DIGITS
    train.write_text((json.dumps(row) + "\n") * 5, encoding="utf-8")
    assert train_gspo.main(args) == 2


def test_bad_line_maps_rejected_without_publishing_partial_training_rows(tmp_path):
    source = tmp_path / "gspo.jsonl"
    source.write_bytes(b"{}\n")
    (tmp_path / "summary.json").write_text(json.dumps(dict(audio_root=str(tmp_path), gspo_rows=1)))
    mapping = tmp_path / "gspo.lines.txt"
    mapping.write_text("100\n200\n")
    dest = tmp_path / "prepared"
    with pytest.raises(ValueError, match="不匹配"):
        prepare(source, dest)
    assert not list(dest.iterdir())
    mapping.write_text("100\n")
    with pytest.raises(SystemExit, match="No valid"):
        prepare(source, dest)
    assert json.loads((dest / "rejects.jsonl").read_bytes())["timestamp_line"] == 100
    assert not (dest / "train.jsonl").exists()


def test_preflight_rejects_unusable_supervision():
    task = dict(timing_mode="span-first", end_policy="eof", duration_seconds=1,
                chunks=[dict(start_seconds=0, end_seconds=1, input_seconds=1)],
                reference_text="你好", speaker_changes=[], language_changes=[], physical_speaker_changes=[],
                alignment=[dict(text="你好", char_start=0, char_end=2, start_ms=0, end_ms=1000)])
    train_gspo.validate_span_task(task)
    for changes in (dict(alignment=[]), dict(speaker_changes=[1]), dict(timing_mode="tail-only"),
                    dict(chunks=[dict(start_seconds=.1, end_seconds=1, input_seconds=1)])):
        with pytest.raises(ValueError):
            train_gspo.validate_span_task(dict(task, **changes))
