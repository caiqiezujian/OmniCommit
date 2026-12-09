"""Run the WAV-folder evaluator on real media with deterministic model replies."""
import json
from pathlib import Path
import shutil
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH / "tools"))
sys.path.insert(0, str(FOURTH))
import transcribe_wav_folders as folders
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated
from fourth_asr.web_eval_settings import WebEvalSettings, parse_web_settings

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="file inference needs FFmpeg")


def wav(path, sample, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(sample.to_bytes(2, "little", signed=True) * round(16000 * seconds))
    return path


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class CheckedBackend:
    """Wave amplitudes identify files; submitted assistant turns must match that file."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.batch_calls = 0

    def generate(self, messages, audios):
        samples = {round(float(a[0]) * 32768) for a in audios}
        assert len(samples) == 1, "audio from different files in a single session"
        replies = self.scripts[samples.pop()]
        history = [m["content"] for m in messages if m["role"] == "assistant"]
        assert history == replies[:len(history)], "assistant history from another file"
        reply = replies[len(history)]
        if isinstance(reply, Exception):
            raise reply
        if messages[-1]["content"] == EOS:
            assert len(history) == len(replies) - 1
        return {"text": reply, "prompt_tokens": 100 + len(history)}

    def generate_batch(self, calls):
        self.batch_calls += 1
        results = []
        for messages, audios, prefix in calls:
            assert not prefix
            try:
                results.append(self.generate(messages, audios))
            except Exception as err:
                results.append(err)
        return results


def settings_for(backend):
    _, args, options = parse_web_settings(["--backend", "replay", "--protocol", "speaker", "--no-recovery"])
    args.backend = "vllm"
    args.model = Path("fixture-merged")
    settings = WebEvalSettings(args, options, "0", "ffmpeg")
    loads = []

    def make_backend():
        loads.append(True)
        return backend

    settings.make_backend = make_backend
    return settings, loads


def test_same_stem_per_folder_keeps_separate_turns_and_raw_replies(tmp_path):
    source, output, events = (tmp_path / name for name in ("test", "output", "events"))
    first = wav(source / "1" / "同名.wav", 12000, 2.25)
    quiet = wav(source / "1" / "quiet.WAV", 8000, 1)
    second = wav(source / "2" / "同名.wav", 16000, 1)
    (source / "empty").mkdir()
    wav(source / "outside.wav", 222, 1)

    scripts = {12000: [WAIT, DIRECT + "你好", DIRECT + SPK_CHANGE + "Hello.", WAIT],
               8000: [WAIT, WAIT], 16000: [DIRECT + "Bonjour.", WAIT]}
    backend = CheckedBackend(scripts)
    settings, loads = settings_for(backend)
    assert folders.run(source, output, events, settings, batch_size=2) == 0
    assert len(loads) == 1 and backend.batch_calls > 0
    assert {p.name for p in output.glob("*.jsonl")} == {"1.jsonl", "2.jsonl", "empty.jsonl"}
    assert read_rows(output / "empty.jsonl") == []
    rows = {r["audio"]: r for r in read_rows(output / "1.jsonl")}
    assert set(rows) == {str(first), str(quiet)}
    assert rows[str(first)]["text"] == "你好\nHello."
    assert rows[str(quiet)]["text"] == ""
    row, = read_rows(output / "2.jsonl")
    assert row["audio"] == str(second) and row["text"] == "Bonjour."

    for path, key in ((first, 12000), (quiet, 8000), (second, 16000)):
        logged = read_rows(events / path.parent.name / (path.stem + ".jsonl"))
        assert [e["raw_text"] for e in logged if e["type"] == "model_reply"] == scripts[key]
        turns = [e for e in logged if e["type"] == "result"]
        assert [t["turn"] for t in turns] == list(range(1, len(scripts[key]) + 1))
        assert [t["action"] for t in turns] == ["WAIT" if s == WAIT else "DIRECT" for s in scripts[key]]
        assert all(t["generation_seconds"] >= 0 for t in turns)
        assert turns[-1]["event"] == "end_of_audio"
        if path == first:
            assert turns[-2]["source_end_seconds"] == 2.25


def test_failed_wav_keeps_prior_turns_and_other_results(tmp_path):
    source, output, events = (tmp_path / name for name in ("test", "output", "events"))
    partial = wav(source / "1" / "partial.wav", 12000, 2)
    good = wav(source / "1" / "good.wav", 8000, 1)
    corrupt = source / "1" / "corrupt.wav"
    corrupt.write_bytes(b"not a WAV")
    scripts = {12000: [DIRECT + "first", RuntimeError("fixture failure")], 8000: [DIRECT + "ok", WAIT]}
    settings, _ = settings_for(CheckedBackend(scripts))
    assert folders.run(source, output, events, settings, batch_size=2) == 2
    rows = {r["audio"]: r for r in read_rows(output / "1.jsonl")}
    assert (rows[str(partial)]["status"], rows[str(partial)]["text"]) == ("partial_error", "first")
    assert (rows[str(corrupt)]["status"], rows[str(corrupt)]["text"]) == ("error", "")
    assert rows[str(good)]["text"] == "ok"
    partial_log = read_rows(events / "1" / "partial.jsonl")
    assert [r["text"] for r in partial_log if r["type"] == "result"] == [DIRECT + "first"]
    assert any(r["type"] == "model_error" for r in partial_log)
    assert any(r["type"] == "error" for r in read_rows(events / "1" / "corrupt.jsonl"))


def test_length_limited_turn_records_both_calls_and_retains_later_transcript(tmp_path):
    source, output, events = (tmp_path / name for name in ("test", "output", "events"))
    wav(source / "1" / "gap.wav", 12000, 3)

    class CappedBackend:
        def __init__(self):
            self.replies = iter([DIRECT + "Before.", "cut 1", "cut 2", DIRECT + "After.", WAIT])

        def generate(self, messages, audios):
            reply = next(self.replies)
            if reply.startswith("cut "):
                raise GenerationTruncated("vllm", 512, 90, 512, 4352, candidate_text=reply)
            return {"text": reply}

    settings, _ = settings_for(CappedBackend())
    assert folders.run(source, output, events, settings, batch_size=1) == 1
    result, = read_rows(output / "1.jsonl")
    assert (result["status"], result["text"]) == ("partial_gap", "Before.\nAfter.")
    log = read_rows(events / "1" / "gap.jsonl")
    assert [(e["turn"], e["raw_text"]) for e in log if e["type"] == "model_error"] == [
        (2, "cut 1"), (2, "cut 2")]
    turns = [e for e in log if e["type"] == "result"]
    assert turns[1]["truncation"]["status"] == "gap"
    assert turns[-1]["event"] == "end_of_audio"
