import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH / "SFT-Scripts"))
import prepare_packing_cache as cache
from fourth_asr.chunk_refs import decode_chunk_ref, encode_chunk_ref

GENERATE_ROWS = cache.generate_rows


class Tokenizer:
    def convert_tokens_to_ids(self, tag):
        return {cache.AUDIO_START: 1, cache.AUDIO_END: 2, cache.AUDIO_PAD: 3}[tag]

    def encode(self, text, add_special_tokens=False):
        assert text == cache.AUDIO_START + cache.AUDIO_END
        return [1, 2]


class Template:
    sampling_rate = 16000
    config = SimpleNamespace(thinker_config=SimpleNamespace(audio_token_id=3))
    mismatch = False

    def encode(self, row, return_length=False):
        ids = []
        refs = iter(row.get("audios", []))
        for message in row["messages"]:
            content = message["content"]
            ids.append(20)
            if content == cache.AUDIO_START + cache.AUDIO_END:
                ids.extend([1, 2])
            elif content == "<audio>":
                n = round(16000 * decode_chunk_ref(next(refs))["input_seconds"])
                ids.extend([1] + [4 if self.mismatch else 3] * (n // 1000) + [2])
            else:
                ids.extend(map(ord, content))
        return {"input_ids": ids, "length": len(ids)}

    def processor(self, *, audio, **kwargs):
        import numpy as np
        return {"feature_attention_mask": SimpleNamespace(sum=lambda dim: np.array([len(a) for a in audio]))}

    def _get_feat_extract_output_lengths(self, frames):
        return frames // 1000


def row(text):
    refs = [encode_chunk_ref("/audio/x.wav", 0, 1, 1),
            encode_chunk_ref("/audio/x.wav", 1, 2, 1),
            encode_chunk_ref("/audio/x.wav", 2, 2.0123, 0.5)]
    messages = [{"role": "system", "content": "Transcribe."}]
    for response in ("<|WAIT|>", text, "<|DIRECT|><|SPK_CHANGE|>好"):
        messages.extend([{"role": "user", "content": "<audio>"}, {"role": "assistant", "content": response}])
    return {"messages": messages, "audios": refs}


def fake_counter(model, tokens):
    return cache.LengthCounter(Template(), Tokenizer())


def fake_generate_rows(**kwargs):
    # Spawned processes start with a fresh module. Substitute only the model.
    with patch.object(cache, "load_counter", fake_counter):
        yield from GENERATE_ROWS(**kwargs)


def test_native_parity_including_tail_padding_and_changed_ids():
    counter = fake_counter(None, None)
    recording = row("<|DIRECT|>test")
    before = json.dumps(recording)
    assert counter.count(recording, verify=True) == counter.count(recording)
    assert counter.audio_token_count.cache_info().misses == 2
    assert json.dumps(recording) == before
    counter.template.mismatch = True
    with pytest.raises(ValueError, match="token sequences differ"):
        counter.count(recording, verify=True)


def test_byte_ranges_cover_every_line_once(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_bytes(('\ufeff{"i":"韩语"}\r\n\n{"i":2}\n{"i":3}').encode())
    size = source.stat().st_size
    records = [record["i"] for start in range(size)
               for _, record in cache.read_range(source, start, start + 1)]
    assert records == ["韩语", 2, 3]


@pytest.mark.parametrize("options, expected", [([], 32), (["--workers", "12"], 12)])
def test_offline_cpu_workers(monkeypatch, options, expected):
    captured = []
    monkeypatch.setattr(cache, "run", captured.append)
    monkeypatch.setattr(sys, "argv", ["prepare_packing_cache.py", "data.jsonl",
                                      "--model", "model", "--output", "cache", *options])
    with patch.dict(cache.os.environ):
        cache.main()
        assert captured[0].workers == expected
        assert cache.os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert cache.os.environ["OMP_NUM_THREADS"] == "1"


@pytest.mark.parametrize("workers", [1, 8])
def test_native_arrow_round_trip(tmp_path, monkeypatch, workers):
    datasets = pytest.importorskip("datasets")
    # Spawn needs a worker importable by name. With pytest's importlib loader,
    # dill can otherwise try to pickle the entire pytest session and its log files.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    from test_packing_cache import fake_generate_rows as worker
    source = tmp_path / "train.jsonl"
    records = [row(f"<|DIRECT|>English 您好 {i}。") for i in range(24)]
    source.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    tokens = Path(str(source) + ".tokens.txt")
    tokens.write_text("<|WAIT|>\n<|DIRECT|>\n<|SPK_CHANGE|>\n", encoding="utf-8")
    out = tmp_path / "cache"
    monkeypatch.setattr(cache, "version", lambda _: "3.14.2")
    monkeypatch.setattr(cache, "load_counter", fake_counter)
    monkeypatch.setattr(cache, "generate_rows", worker)
    monkeypatch.setitem(sys.modules, "swift.llm.infer", SimpleNamespace(
        get_cached_dataset=lambda args: ([datasets.load_from_disk(args.cached_dataset[0])], [])))
    cache.run(SimpleNamespace(dataset=source, model=tmp_path, output=out, tokens_file=None,
                              workers=workers, verify_rows=2, shuffle_seed=None))
    saved = datasets.load_from_disk(str(out))
    assert list(saved) == [dict(r, length=fake_counter(None, None).count(r)) for r in records]
    assert (out / "tokens.txt").read_bytes() == tokens.read_bytes()
    summary = json.loads((out / "fourth_cache.json").read_text(encoding="utf-8"))
    assert summary["rows"] == len(records)
    assert summary["workers"] == workers


def test_launcher_passes_only_cached_dataset(tmp_path):
    from Fourth.tests.test_training_launchers import find_bash
    import shutil
    shutil.copy(FOURTH / "SFT-Scripts" / "train_sft.sh", tmp_path)
    (tmp_path / "model").mkdir()
    folder = tmp_path / "train.cache"
    folder.mkdir()
    for name in ("check.jsonl", "tokens.txt", "fourth_cache.json", "dataset_info.json", "state.json"):
        (folder / name).touch()
    run = subprocess.run([find_bash(), "-c", '''
python3() { printf '%s\n' "$@"; }
export -f python3
bash ./train_sft.sh model train.cache out --gpu-ids 0,1,2,3
'''], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    args = run.stdout.splitlines()
    assert args[args.index("--cached_dataset") + 1] == "train.cache"
    assert "--dataset" not in args
    assert args[args.index("--split_dataset_ratio") + 1] == "0"
    assert "train.cache/check.jsonl" in args and "train.cache/tokens.txt" in args
