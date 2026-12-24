"""预检、原地更新及训练模板的热词监督检查。"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Data-Scripts"), str(ROOT / "tests")]
import update_train_prompt as update
from test_migrate_entity_references import hint, HINT, example, dump, read, cache
from test_history_supervision import Base
from fourth_asr.sft_checks import check_cache_manifest, read_tokens
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS

pytest_plugins = ["test_history_supervision"]


def run(path, *flags, valid=True):
    p = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "Data-Scripts/check_train_prompt.py"),
                        str(path), *flags], cwd=path.parent, capture_output=True, encoding="utf8", timeout=45)
    assert (p.returncode == 0) == valid, p.stdout + p.stderr
    return p.stderr


def data(folder):
    path = folder / "原音.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(bytes(64000))
    rows = [example(["好", None], path), hint(example([None, "香槟"], path), 2)]
    rows[1]["messages"][0]["content"] = "手写旧指令"
    return rows


def test_all_rows_and_audio_and_index(tmp_path):
    rows = data(tmp_path)
    src = dump(tmp_path / "train.jsonl", rows)
    turns = tmp_path / "turns.jsonl"

    def index():
        return [dict(train_sha256=hashlib.sha256(line).hexdigest()) for line in src.read_bytes().splitlines()]
    dump(turns, index())
    run(src)
    for row in rows:
        row["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
    assert read(src) == rows and read(turns) == index()
    assert read_tokens(str(src) + ".tokens.txt") == set(update.TOKENS)
    report = json.loads(Path(str(src) + ".preflight.json").read_bytes())
    assert report["updated"] == 2 and report["entity_rows"] == 1 and report["entity_turns"] == 1
    assert json.loads(src.read_bytes()[report["first_offsets"]["entity"]:]) == rows[1]
    times = [f.stat().st_mtime_ns for f in (src, turns)]
    run(src, "--audio", "decode")
    assert times == [f.stat().st_mtime_ns for f in (src, turns)]


@pytest.mark.parametrize("issue", ["audio", "reply", "hint", "tokens", "gap"])
def test_invalid_last_row_never_publishes(tmp_path, issue):
    rows = data(tmp_path)
    src = tmp_path / "train.jsonl"
    if issue == "audio":
        rows[1] = example([None, "缺音频"], tmp_path / "missing.wav")
    elif issue == "reply":
        rows[1]["messages"][4]["content"] = "<|DIRECT|> "
    elif issue == "hint":
        rows[1]["messages"][3]["content"] = "Entity Reference: <|WAIT|>\n<audio>"
    elif issue == "gap":
        rows[1]["audios"][1] = rows[1]["audios"][0]
    else:
        Path(str(src) + ".tokens.txt").write_text("<|WAIT|>\n", encoding="utf8")
    before = dump(src, rows).read_bytes()
    error = run(src, valid=False)
    assert "第 2 行" in error or issue == "tokens"
    assert src.read_bytes() == before and not Path(str(src)+".preflight.json").exists()


def test_offsets_across_blocks_and_sparse_prompt(tmp_path, monkeypatch):
    rows = data(tmp_path)
    src = dump(tmp_path / "train.jsonl", [rows[0]] * 5 + [rows[1]])
    monkeypatch.setattr(update, "BLOCK", 1200)
    update.update(src, workers=2, check="none")
    report = json.loads(Path(str(src) + ".preflight.json").read_bytes())
    assert report["first_offsets"]["plain"] == 0
    assert json.loads(src.read_bytes()[report["first_offsets"]["entity"]:])["messages"][3]["content"] == HINT
    assert len(read(src)) == 6


def test_hint_survives_arrow_and_is_excluded_from_loss(tmp_path, template, monkeypatch):
    datasets = pytest.importorskip("datasets")
    src = dump(tmp_path / "train.jsonl", data(tmp_path))
    run(src)
    original = Base._encode
    monkeypatch.setattr(template.tokenizer, "tags", template.tokenizer.tags + ["<|im_start|>"])

    def encode(self, inputs):
        # 测试替身只会处理音频轮，EOS 用户消息不能贡献额外的音频标记。
        inputs.messages = [m for m in inputs.messages if m["content"] != "<end_of_audio>"]
        out = original(self, inputs)
        for msg in inputs.messages:
            if msg["content"].startswith("Entity Reference:"):
                prefix, marker = msg["content"].split("\n")
                ids = [8] + self.tokenizer.encode("user\n" + prefix + "\n")
                pos = [i for i, token in enumerate(out["input_ids"]) if token == 1][1]
                ids += [1] + ([3]*7 if marker == "<audio>" else [])
                out["input_ids"][pos:pos+1] = ids
                out["labels"][pos:pos+1] = [-100]*len(ids)
                out["loss_scale"][pos:pos+1] = [0]*len(ids)
        out["length"] = len(out["input_ids"])
        return out

    monkeypatch.setattr(Base, "_encode", encode)
    counter = cache.LengthCounter(template, template.tokenizer)
    counter.audio_token_count = lambda n, longest: 7
    monkeypatch.setattr(cache, "version", lambda _: "3.14.2")
    monkeypatch.setattr(cache, "load_counter", lambda *a: counter)
    monkeypatch.setitem(sys.modules, "swift.llm.infer", SimpleNamespace(
        get_cached_dataset=lambda args: ([datasets.load_from_disk(args.cached_dataset[0])], [])))
    folder = tmp_path / "train.cache"
    cache.run(SimpleNamespace(dataset=src, model=tmp_path, output=folder, tokens_file=None,
                              workers=1, verify_rows=1, shuffle_seed=None))
    saved = datasets.load_from_disk(str(folder))
    manifest = folder / "fourth_cache.json"
    assert json.loads(manifest.read_bytes())["entity_probe_verified"]
    assert saved[1]["messages"] == read(src)[1]["messages"] == read(folder / "check.jsonl")[0]["messages"]
    check_cache_manifest(manifest, folder / "tokens.txt")
    encoded = template.encode(saved[1])
    encoded["labels"][encoded["input_ids"].index(8)+1] = 9
    with pytest.raises(ValueError, match="答案监督"):
        cache.check_entity_inputs(counter, saved[1], encoded)
    src.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="重新构建"):
        check_cache_manifest(manifest, folder / "tokens.txt")
