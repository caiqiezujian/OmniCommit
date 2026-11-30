"""Run the two manifest CLIs with concurrent, independent streaming sessions."""
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
import shutil
import wave

import pytest


FOURTH = Path(__file__).resolve().parents[1]
FIELD = "prediction"


def make_language(root, lang, recordings):
    directory = root / lang / "splited_audios"
    directory.mkdir(parents=True)
    rows = []
    for sample, prediction in recordings:
        name = f"{sample}.wav"
        with wave.open(str(directory / name), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            for value in (sample, sample + 1):
                wav.writeframes(value.to_bytes(2, "little", signed=True) * 16000)
        row = {"audio": name, "text": "reference"}
        if prediction is not None:
            row[FIELD] = prediction
        rows.append(row)
    path = directory.parent / "splited_manifest.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="File transcription requires FFmpeg")
def test_batch_keeps_audio_turns_separate_in_overwrite_and_fill_modes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FOURTH / "tools"))
    runner = import_module("transcribe_manifests")
    fill = import_module("transcribe_missing_manifests")
    from fourth_asr.protocol import DIRECT, EOS, WAIT, get_protocol
    from fourth_asr.service_backend import read_export_protocol

    tokens_file = tmp_path / "tokens.txt"
    tokens_file.write_text("\n".join(get_protocol("speaker").tokens), encoding="utf-8")
    tokens, meta = read_export_protocol(tokens_file)
    (tmp_path / "omnicommit_tokens.json").write_text(json.dumps({**meta, "tokens": tokens}))
    config = tmp_path / "web_config.sh"
    config.write_bytes(b"ASR_MODEL=.\nSILERO_VAD_MODEL=''\nWEB_ARGS=(--backend vllm --chunk-ms 1000 --recovery)\n")
    de = make_language(tmp_path, "de", [(100, "old"), (200, None)])
    en = make_language(tmp_path, "en", [(300, ""), (400, "keep")])
    fr = make_language(tmp_path, "fr", [(500, None)])
    original_en = en.read_bytes()
    original_fr = fr.read_bytes()
    argv = ["--root", str(tmp_path), "--field", FIELD, "--web-config", str(config), "--batch-size", "2"]
    loads, groups = [], []
    turns = defaultdict(list)

    class Engine:
        def generate_batch(self, calls):
            batch = []
            replies = []
            for messages, audios, prefix in calls:
                assert not prefix
                assert all(len(audio) == 16000 for audio in audios)
                values = [round(float(audio[0]) * 32768) for audio in audios]
                sample = values[0]
                batch.append(sample)
                prior = [m["content"] for m in messages if m["role"] == "assistant"]
                body = f"word{sample}"
                if messages[-1]["content"] == EOS:
                    assert values == [sample, sample + 1]
                    assert prior == [WAIT, DIRECT + body]
                    turns[sample].append("end")
                    reply = WAIT
                else:
                    assert values == [sample, sample + 1][:len(values)]
                    assert prior == [WAIT][:len(values) - 1]
                    turns[sample].append(len(values))
                    reply = WAIT if len(values) == 1 else DIRECT + body
                replies.append({"text": reply})
            groups.append(batch)
            return replies

    def load(args):
        assert not args.enable_recovery
        assert args.backend == "vllm" and args.max_batch_size == 2
        loads.append(args.model)
        return Engine()

    monkeypatch.setattr("fourth_asr.web_eval_settings.build_backend", load)
    # FFmpeg startup time differs across machines. Wait for both independent WAVs
    # on the first dispatch, then exercise the normal BatchBackend scheduling loop.
    class JoinedFirstBatch(runner.BatchBackend):
        joined = False

        def _next_batch(self, running=0):
            if not self.joined:
                with self._condition:
                    self._condition.wait_for(lambda: len(self._queue) == 2 or self._closing, timeout=10)
                self.joined = True
            return super()._next_batch(running)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "BatchBackend", JoinedFirstBatch)
        assert runner.main([*argv, "--languages", "de"]) == 0

    assert [r[FIELD] for r in json.loads(de.read_bytes())] == ["word100", "word200"]
    assert set(groups[0]) == {100, 200}
    assert all(len(set(group)) == len(group) for group in groups)
    assert turns == {100: [1, 2, "end"], 200: [1, 2, "end"]}
    assert en.read_bytes() == original_en and fr.read_bytes() == original_fr

    saved_de = de.read_bytes()
    assert fill.main([*argv, "--languages", "de", "en"]) == 0
    assert [r[FIELD] for r in json.loads(en.read_bytes())] == ["word300", "keep"]
    assert de.read_bytes() == saved_de and fr.read_bytes() == original_fr
    assert turns == {sample: [1, 2, "end"] for sample in (100, 200, 300)}
    assert len(loads) == 2

    assert fill.main([*argv, "--languages", "de", "en"]) == 0
    assert len(loads) == 2
