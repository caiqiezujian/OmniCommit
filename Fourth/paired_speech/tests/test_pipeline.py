"""Exercise the actual CLI, shard protocol, WAV reader and 1s writer without a GPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

FOURTH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FOURTH))
from bc_realign import resegment as qwen
from bc_realign.resegment_response import checked_cuts
from bc_realign.run import dump, load
from paired_speech import align, run, segment


def _read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_shards_keep_original_and_term_boundaries(tmp_path):
    work, pairs, terms = (
        tmp_path / "qwen",
        tmp_path / "pairs.jsonl",
        tmp_path / "terms.txt",
    )
    terms.write_text("Cloud Native\n不在正文\n", encoding="utf-8-sig")
    text = "我在测试 Cloud Native 和 Ascend P2。"
    pairs.write_bytes(
        b"".join(
            dump({"id": str(i), "text": text, "audio": f"{i}.wav"}) for i in range(129)
        )
    )
    args = [
        "segment",
        "--work-dir",
        str(tmp_path),
        "--terms-file",
        str(terms),
        "--prepare-only",
    ]
    run.main(args)
    assert [p["count"] for p in qwen.manifest(work)["parts"]] == [128, 1]
    preview = load(work / "prompt_preview.json")
    assert json.loads(preview[-1]["content"]) == {
        "blocks": [text],
        "terms": ["Ascend P2", "Cloud Native"],
    }
    assert "0.wav" not in str(preview)
    row = _read(work / "inputs/000000.jsonl")[0]
    assert row["job"]["blocks"] == [{"language": "zh", "text": text}]
    for wrong in (
        ["我在测试", " Cloud", " Native", " 和 Ascend P2。"],
        ["我在测试", " Cloud Native", " 和 Ascend", " P2。"],
        ["我在测试", " 云原生", " 和 Ascend P2。"],
    ):
        with pytest.raises(ValueError):
            checked_cuts(row["job"], json.dumps([wrong]))
    run.main(args)
    with pytest.raises(ValueError, match="实际术语"):
        segment._prepare(pairs, work, None)
    pairs.write_bytes(pairs.read_bytes().replace(b"P2", b"P3"))
    with pytest.raises(ValueError, match="切分断点"):
        segment._prepare(pairs, work, terms)


def test_bad_inputs(tmp_path):
    work, pairs = tmp_path / "qwen", tmp_path / "pairs.jsonl"
    with pytest.raises(ValueError, match="正式整理"):
        segment._prepare(pairs, work, None)
    pairs.write_bytes(b"")
    with pytest.raises(ValueError, match="为空"):
        segment._prepare(pairs, work, None)
    pairs.write_bytes(dump({"id": "a", "audio": "test.wav", "text": "你好"}) * 2)
    with pytest.raises(ValueError, match="重复"):
        segment._prepare(pairs, work, None)
    assert not work.exists()


# Imported in the vLLM subprocess, including the retry pass. Only generation
# is faked: the original B/C prompt construction and cut validation both run.
VLLM = """
import json
from pathlib import Path
from types import SimpleNamespace as Obj

class SamplingParams:
    def __init__(self, **kwargs):
        pass

class LLM:
    def __init__(self, model, **kwargs):
        self.root = Path(model)
    def get_tokenizer(self):
        return self
    def apply_chat_template(self, messages, **kwargs):
        return [ord(c) for c in messages[-1]["content"]]
    def encode(self, s, **kwargs):
        return list(s)
    def generate(self, prompts, **kwargs):
        replies = []
        for p in prompts:
            text, = json.loads("".join(map(chr, p["prompt_token_ids"])))["blocks"]
            with (self.root / "sent.txt").open("a", encoding="utf8") as f:
                print(text, file=f)
            phrases = ["今天测试", "Ascend P2。"] if "Ascend" in text else ["改写了正文。"]
            replies.append(Obj(outputs=[Obj(text=json.dumps([phrases]), finish_reason="stop")]))
        return replies
"""


def test_cli_from_move_to_recast(tmp_path, monkeypatch):
    src, dest, work, model = [
        tmp_path / name for name in ("src", "audio", "work", "model")
    ]
    src.mkdir()
    model.mkdir()
    (model / "config.json").write_text("{}")
    (tmp_path / "vllm.py").write_text(VLLM, encoding="utf8")
    env = dict(
        os.environ,
        PYTHONPATH=str(tmp_path),
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for name, text in [("001", "今天测试 Ascend P2。"), ("002", "保留原始正文。")]:
        (src / f"{name}.text").write_text(text, encoding="utf8")
        with wave.open(str(src / f"{name}.WAV"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "audio"))
            f.writeframes(b"\x11\x10" * 32000)

    def cli(step, *args):
        cmd = [
            sys.executable,
            str(FOURTH / "paired_speech/run.py"),
            step,
            "--work-dir",
            str(work),
            *args,
        ]
        subprocess.run(cmd, env=env, cwd=tmp_path, check=True, timeout=90)

    cli("collect", str(src), str(dest), "--mode", "move")
    assert len(_read(work / "pairs.jsonl")) == 2
    assert len(list(src.glob("*.text"))) == 2 and not list(src.glob("*.WAV"))
    cli("segment", "--model", str(model), "--retries", "1")
    assert load(work / "segment_summary.json")["review"] == 1
    assert _read(work / "segment_review.jsonl")[0]["segmentation"]["attempts"] == 2
    (item,) = _read(work / "segmented.jsonl")
    assert item["segments"] == ["今天测试", " Ascend P2。"]
    sent = model / "sent.txt"
    expected = sent.read_bytes()
    assert len(expected.splitlines()) == 3
    cli("segment")
    assert sent.read_bytes() == expected
    cli("segment", "--retry-failed")
    assert sent.read_text(encoding="utf8").count("Ascend") == 1

    class FakeModel:
        def align_joint(self, requests):
            assert len(requests) == 1 and requests[0][1] == [
                (s, "Chinese") for s in item["segments"]
            ]
            return [
                (
                    [(0, 720), (800, 1830)],
                    {"valid": True, "zero_words": 0, "max_move_ms": 0},
                )
            ]

    def launch(gpus, options, pending):
        for path, rows in pending:
            path.write_bytes(dump(align._batch(rows, FakeModel())))

    monkeypatch.setattr(align, "_launch", launch)
    run.main(["align", "--work-dir", str(work), "--align-model", str(model)])
    source = work / "timestamped.jsonl"
    (row,) = _read(source)
    assert row["audios"] == [item["audio"]]
    assert "".join(t["text_plain"] for t in row["timestamps"]) == item["text"]
    assert all(t["text"].startswith("<zh><spk1>") for t in row["timestamps"])
    target = work / "sft"
    subprocess.run(
        [
            sys.executable,
            str(FOURTH / "Data-Scripts/recast_1s.py"),
            str(source),
            "--output-dir",
            str(target),
            "--focused-prompt",
            "--workers",
            "1",
        ],
        env=env,
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
    (train,) = _read(target / "train.1000ms.jsonl")
    assert len(train["audios"]) == 2 and len(_read(target / "turns.jsonl")) == 1
    speech = "".join(
        m["content"] for m in train["messages"] if m["role"] == "assistant"
    )
    assert "Ascend P2" in speech and "SPK_CHANGE" not in speech
    assert load(target / "summary.json")["rejected"] == 0
