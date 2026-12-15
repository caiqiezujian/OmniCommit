"""Single-GPU translator plumbing with genuine SQLite checkpoints and an offline vLLM double."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_build_history_intervention import builder, example, lines, training_file
import translate_pipeline as http
import translate_vllm as mt


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(mt, "language_detector", lambda: None)
    root = tmp_path / "plan"
    shards = root / "shards"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(b"{}")
    examples = [example(tmp_path / f"{i}.wav", i, i) for i in range(1, 6)]
    train = training_file(tmp_path, [row for row, _ in examples])
    plan = [item for _, item in examples]
    for item in plan:
        item.pop("translations")
    digest = hashlib.sha256()
    for i in range(16):
        folder = shards / f"part-{i:02d}"
        folder.mkdir(parents=True)
        raw = (mt.dump(plan[i]) + "\n").encode() if i < len(plan) else b""
        (folder / "input.txt").write_bytes(raw)
        digest.update(raw)
    output = root / "vllm_translations"
    prompts, batches, configs = [], [], []
    values = {"내일": "明天", "아홉 시에.": "九点。"}

    class Engine:
        def __init__(self, **kwargs):
            configs.append(kwargs)

        def get_tokenizer(self):
            return self

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is add_generation_prompt is False
            message, = messages
            assert message["role"] == "user"
            return message["content"]

        def __call__(self, texts, **kwargs):
            assert kwargs["add_special_tokens"] is False
            return {"input_ids": [list(text.encode()) for text in texts]}

        def generate(self, requests, params, use_tqdm):
            assert params.n == 1 and params.temperature == 0 and not use_tqdm
            batches.append(len(requests))
            results = []
            for request in requests:
                ids = request["prompt_token_ids"]
                message = bytes(ids).decode()
                assert "中文" in message and "회의실" not in message
                text = message.split("\n\n")[-1]
                prompts.append(text)
                answer = values[text]
                results.append(SimpleNamespace(prompt_token_ids=ids, outputs=[
                    SimpleNamespace(finish_reason="stop", text=answer)]))
            return results

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace))

    def run(*args):
        monkeypatch.setattr(sys, "argv", [mt.__file__, str(shards), "--model", str(model), *args])
        return mt.main()

    return SimpleNamespace(**locals())


def test_old_partial_skips_only_complete_segments_and_merges_in_original_order(task):
    t = task
    old = t.root / "state.sqlite3"
    with closing(sqlite3.connect(old)) as db:
        http.setup_state(db, {"checksums": [t.digest.hexdigest()]})
        with db:
            for i, status, texts in [(1, "ok", ["明日 ", "上午九时。"]), (2, "partial", ["翌日 "]),
                                     (3, "failed", []), (4, "timeout", [])]:
                db.execute("INSERT INTO results VALUES (?,?,?)", (i, status, mt.dump({"translations": texts})))
    original = old.read_bytes()
    assert t.run("--check-only") == 0 and not t.configs
    assert t.run("--batch-size", "128") == 0
    assert sorted(t.prompts) == sorted(t.values)
    assert t.configs[0]["max_num_seqs"] == 128 and t.configs[0]["tensor_parallel_size"] == 1
    assert old.read_bytes() == original
    translated = t.output / "translated.jsonl"
    records = lines(translated)
    assert records[0] == dict(t.plan[0], translations=["明日 ", "上午九时。"])
    assert records[1] == dict(t.plan[1], translations=["翌日 ", "九点。"])
    assert records[2:] == [dict(row, translations=["明天 ", "九点。"]) for row in t.plan[2:]]
    stats = builder.build_dataset(t.train, translated, t.root / "train.intervention.jsonl",
                                  workers=1, legacy_plan=True)
    assert stats["intervention_rows"] == 5 and stats["masked_turns"] == 10
    assert t.run("--batch-size", "512") == 0 and len(t.configs) == 1


def test_standalone_only_shards_and_benchmark_never_commit_test_outputs(task, monkeypatch):
    t = task
    proc = subprocess.run([sys.executable, "-I", "-S", "-B", "-X", "utf8", mt.__file__, str(t.shards),
                           "--check-only"], capture_output=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    monkeypatch.setattr(mt, "BENCHMARK_SIZES", (1, 2))
    assert t.run("--benchmark") == 0
    assert not (t.output / "translated.jsonl").exists()
    assert t.configs[0]["enable_prefix_caching"] is False
    assert t.batches == [1, 1, 1, 2, 2]
    t.prompts.clear()
    assert t.run() == 0
    assert len(t.prompts) == 2 and len(lines(t.output / "translated.jsonl")) == 5


def test_reuse_export_and_retry_only_missing_piece(task):
    t = task
    one = dict(t.plan[0], translations=["明日 ", "上午九时。"])
    (t.root / "translated.jsonl").write_text(mt.dump(one) + "\n", encoding="utf-8")
    t.values["내일"] = "wrong script"
    assert t.run() == 0
    assert lines(t.output / "translated.jsonl") == [one]
    rejected = lines(t.output / "failures.jsonl")
    assert len(rejected) == 4 and rejected[0]["errors"] == [{"turn": 2, "reason": "wrong_script"}]
    t.values["내일"] = "明天"
    t.prompts.clear()
    assert t.run("--retry-failed") == 0
    assert t.prompts == ["내일"] and len(lines(t.output / "translated.jsonl")) == 5


def test_abort_and_resume_next_batch(task, monkeypatch):
    t = task
    decode = mt.Translator.decode
    with monkeypatch.context() as m:
        def interrupted(self, batch):
            if t.prompts:
                raise KeyboardInterrupt()
            return decode(self, batch)
        m.setattr(mt.Translator, "decode", interrupted)
        assert t.run("--batch-size", "1") == 130
    assert not (t.output / "translated.jsonl").exists()
    assert t.run() == 0 and len(t.prompts) == 2
    file = t.shards / "part-00" / "input.txt"
    file.write_bytes(file.read_bytes() + b"\n")
    assert t.run() == 2


def test_wrong_database_cannot_seed_plan(task):
    t = task
    with closing(sqlite3.connect(t.root / "state.sqlite3")) as db:
        http.setup_state(db, {"checksums": ["different"]})
    assert t.run() == 2 and not t.configs
    assert not (t.output / "translated.jsonl").exists()


def test_output_filters_and_directions():
    assert "俄语" in mt.prompt("zh", "ru", "你好")
    assert "German" in mt.prompt("ko", "de", "안녕하세요")
    assert mt.validate("  привет ", "你好", "ru", None) == ("привет", None)
    assert mt.validate("你好", "안녕", "en", None)[1] == "wrong_script"
    assert mt.validate("OK", "OK", "fr", None)[1] == "unchanged"
    assert mt.validate("<|WAIT|>", "Hello", "zh", None)[0] is None
    assert mt.validate("ありがとう", "谢谢", "ja", None)[0] == "ありがとう"
