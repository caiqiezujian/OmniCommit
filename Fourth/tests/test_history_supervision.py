"""Exercise the actual Fourth hook before packing, including a sparse mixed Arrow cache."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unicodedata

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH / "SFT-Scripts"))
sys.path.insert(0, str(FOURTH))
from fourth_asr.chunk_refs import encode_chunk_ref
from fourth_asr.history_intervention import mask_history_text, validate_intervention
from fourth_asr.sft_checks import check_cache_manifest
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
import audit_encoded_lengths as audit
import prepare_packing_cache as cache


class Tokenizer:
    tags = [cache.AUDIO_START, cache.AUDIO_END, cache.AUDIO_PAD, "<|im_end|>", DIRECT, WAIT, SPK_CHANGE]

    def convert_tokens_to_ids(self, text):
        return self.tags.index(text) + 1

    def encode(self, text, **kwargs):
        if text == "<|im_start|>assistant\n":
            return [10, 11, 12]
        if text == cache.AUDIO_START + cache.AUDIO_END:
            return [1, 2]
        prefix = []
        for tag in (DIRECT, SPK_CHANGE, WAIT):
            if text.startswith(tag):
                prefix.append(self.convert_tokens_to_ids(tag))
                text = text[len(tag):]
        return prefix + [ord(c) + 100 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(self.tags[t - 1] if 0 < t <= len(self.tags) else chr(t - 100) for t in ids)


class Base:
    tokenizer = Tokenizer()
    sampling_rate = 16000
    config = SimpleNamespace(thinker_config=SimpleNamespace(audio_token_id=3))
    weights = True

    def _preprocess_inputs(self, inputs):
        return inputs

    def encode(self, row, return_length=False):
        return self._encode(SimpleNamespace(messages=row["messages"], audios=row.get("audios", []),
                                            extra_kwargs={k: v for k, v in row.items()
                                                          if k not in ("audios", "messages")}))

    def _encode(self, inputs):
        assert "history_intervention" not in inputs.extra_kwargs
        ids, labels = [], []
        for m in inputs.messages:
            if m["role"] == "assistant":
                text = m["content"]
                payload = []
                for tag in (DIRECT, SPK_CHANGE, WAIT):
                    if text.startswith(tag):
                        payload.append(self.tokenizer.convert_tokens_to_ids(tag))
                        text = text[len(tag):]
                payload.extend(ord(c) + 100 for c in text)
                ids.extend([10, 11, 12] + payload + [4])
                labels.extend([-100] * 3 + payload + [4])
            elif m["role"] == "user":
                audio = [1] + ([3] * 7 if m["content"] == "<audio>" else []) + [2]
                ids.extend(audio)
                labels.extend([-100] * len(audio))
        result = dict(input_ids=ids, labels=labels, length=len(ids))
        if self.weights:
            result["loss_scale"] = [float(t != -100) for t in labels]
        return result

    def data_collator(self, packs):
        import numpy as np
        examples, = packs
        return {k: np.asarray([[t for ex in examples for t in ex[k]]])
                for k in ("input_ids", "labels", "loss_scale") if k in examples[0]}


@pytest.fixture
def template(monkeypatch):
    monkeypatch.delenv("OMNICOMMIT_REQUIRE_HISTORY", raising=False)
    registry = SimpleNamespace(TEMPLATE_MAPPING={"qwen3_omni": SimpleNamespace()}, register_template=lambda x: None)
    monkeypatch.setitem(sys.modules, "swift.template.register", registry)
    monkeypatch.setitem(sys.modules, "swift.template.templates.qwen", SimpleNamespace(Qwen3OmniTemplate=Base))
    path = FOURTH / "SFT-Scripts" / "omnicommit_fourth_sft_plugin.py"
    spec = importlib.util.spec_from_file_location("history_plugin", path)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin.OmniCommitQwen3OmniTemplate()


def recording():
    replies = [DIRECT + "好", DIRECT + SPK_CHANGE + "明天 ", WAIT, DIRECT + "九点。",
               WAIT, DIRECT + "아침에", DIRECT + "明天 "]
    messages = [{"role": "system", "content": "Transcribe."}]
    for text in replies:
        messages.extend([{"role": "user", "content": "<audio>"}, {"role": "assistant", "content": text}])
    return {"messages": messages, "audios": [encode_chunk_ref("/data/a.wav", i, i+1, 1)
                                             for i in range(len(replies))],
            "history_intervention": dict(source_lang="ko", target_lang="zh", masked_turns=[2, 4], recovery_turn=6)}


def aligned_recording():
    row = recording()
    row["history_intervention"].update(train_line=123, timestamp_line=52, masked_turns=[2], recovery_turn=3)
    row["messages"][6]["content"] = DIRECT + "아침에 만나요."
    return row


def test_normalized_tokens_are_allowed_but_mismatched_ids_fail_before_masking(template, monkeypatch):
    row = aligned_recording()
    row["messages"][4]["content"] = DIRECT + SPK_CHANGE + "Cafe\u0301"
    normalized = deepcopy(row)
    normalized["messages"][4]["content"] = DIRECT + SPK_CHANGE + "Café"
    replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    meta = normalized.pop("history_intervention")
    encoded = Base().encode(normalized)
    encode = template.tokenizer.encode
    monkeypatch.setattr(template.tokenizer, "encode",
                        lambda text, **kwargs: encode(unicodedata.normalize("NFC", text), **kwargs))
    actual = deepcopy(encoded)
    mask_history_text(actual, template.tokenizer, replies, meta["masked_turns"], recovery_turn=3)
    assert actual["input_ids"] == encoded["input_ids"]
    assert audit.check_assistant_turns(row["messages"], actual, template.tokenizer, masked_turns=[2]) == 4
    # A genuine ID mismatch in the next supervised turn must not partially change labels.
    replies[2] = DIRECT + "잘못된 결과"
    before = deepcopy(encoded)
    with pytest.raises(ValueError, match="Token mismatch at assistant turn 3"):
        mask_history_text(encoded, template.tokenizer, replies, [2], recovery_turn=3)
    assert encoded == before


def test_every_intervention_checked_even_outside_native_probes(tmp_path, template, monkeypatch):
    row = aligned_recording()
    plain = deepcopy(row)
    plain.pop("history_intervention")
    source = tmp_path / "train.jsonl"
    source.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in [plain, row]))
    counter = cache.LengthCounter(template, template.tokenizer)
    counter.audio_token_count = lambda n, longest: 7
    monkeypatch.setattr(cache, "load_counter", lambda *args: counter)
    encode = template.tokenizer.encode
    target = row["messages"][4]["content"]
    monkeypatch.setattr(template.tokenizer, "encode", lambda text, **kw: encode(text, **kw) + [42] *
                        (text == target))
    with pytest.raises(ValueError, match=r"train_line=123 timestamp_line=52.*Token mismatch at assistant turn 2"):
        template.encode(row)
    gen = cache.generate_rows([(0, source.stat().st_size)], source, str(tmp_path), "[]", aligned=True)
    assert next(gen)["history_intervention"] is None
    with pytest.raises(ValueError, match=r"train_line=123 timestamp_line=52.*Token mismatch at assistant turn 2"):
        next(gen)


@pytest.mark.parametrize("weights", [True, False])
def test_only_selected_body_is_masked_and_identical_later_text_still_supervised(template, weights):
    template.weights = weights
    row = recording()
    expected = Base().encode({k: row[k] for k in ("messages", "audios")})
    result = template.encode(row)
    assert result["input_ids"] == expected["input_ids"]
    start = result["input_ids"].index(7) + 1  # SPK_CHANGE
    second = result["input_ids"].index(100 + ord("九"))
    positions = set(range(start, start + 3)) | set(range(second, second + 3))
    for i, label in enumerate(result["labels"]):
        assert label == (-100 if i in positions else expected["labels"][i])
        if weights:
            assert result["loss_scale"][i] == (0.0 if i in positions else expected["loss_scale"][i])
    assert audit.check_assistant_turns(row["messages"], result, template.tokenizer, masked_turns=[2, 4]) == 6
    with pytest.raises(ValueError, match="remains supervised"):
        audit.check_assistant_turns(row["messages"], expected, template.tokenizer, masked_turns=[2, 4])
    result["labels"][start - 1] = -100
    with pytest.raises(ValueError, match="masked or changed"):
        audit.check_assistant_turns(row["messages"], result, template.tokenizer, masked_turns=[2, 4])


def test_missing_column_and_invalid_masks_fail_closed(template, monkeypatch):
    monkeypatch.setenv("OMNICOMMIT_REQUIRE_HISTORY", "1")
    row = recording()
    meta = row.pop("history_intervention")
    with pytest.raises(ValueError, match="Missing history"):
        template.encode(row)
    row["history_intervention"] = None
    assert template.encode(row) == Base().encode({k: row[k] for k in ("messages", "audios")})
    replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    for turns in ([], [0], [True], [2, 2], [2], [2, 3], [4, 2], [2, 4, 6]):
        with pytest.raises(ValueError):
            validate_intervention(dict(meta, masked_turns=turns), replies, len(row["audios"]))


@pytest.mark.parametrize("key", ["labels", "loss_scale"])
def test_preflight_rejects_collator_losing_mask(template, monkeypatch, key):
    row = recording()
    row["length"] = len(template.encode(row)["input_ids"])
    def broken_collator(packs):
        batch = Base.data_collator(template, packs)
        batch[key][0, list(batch["input_ids"][0]).index(100 + ord("九"))] = 1
        return batch
    monkeypatch.setattr(template, "data_collator", broken_collator)
    with pytest.raises(ValueError, match="changed " + key):
        cache.check_history_packing(cache.LengthCounter(template, template.tokenizer), [row])


@pytest.mark.parametrize("aligned", [False, True])
def test_real_arrow_keeps_intervention_and_audits_sparse_row(tmp_path, template, monkeypatch, capsys, aligned):
    datasets = pytest.importorskip("datasets")
    changed = aligned_recording() if aligned else recording()
    masks = 1 if aligned else 2
    normal = deepcopy(changed)
    normal.pop("history_intervention")
    normal["messages"][4]["content"] = DIRECT + SPK_CHANGE + "내일입니다"
    normal["messages"][8]["content"] = DIRECT + "아홉시"
    records = [normal, normal, changed, normal]
    source = tmp_path / "train.intervention.jsonl"
    source.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in records))
    Path(str(source) + ".tokens.txt").write_text("\n".join([WAIT, DIRECT, SPK_CHANGE]), encoding="utf-8")
    with source.open("rb") as f:
        f.readline()
        f.readline()
        offset = f.tell()
    report = dict(output_jsonl=str(source), first_intervention_offset=offset, first_plain_offset=0,
                  train_rows=4, intervention_rows=1, masked_turns=masks, alignment_version=2 if aligned else 1)
    (tmp_path / "intervention_stats.json").write_text(json.dumps(report), encoding="utf-8")
    counter = cache.LengthCounter(template, template.tokenizer)
    counter.audio_token_count = lambda n, longest: 7
    monkeypatch.setattr(cache, "version", lambda name: "3.14.2")
    monkeypatch.setattr(cache, "load_counter", lambda *a: counter)
    monkeypatch.setitem(sys.modules, "swift.llm.infer", SimpleNamespace(
        get_cached_dataset=lambda args: ([datasets.load_from_disk(args.cached_dataset[0])], [])))
    out = tmp_path / "cache"
    cache.run(SimpleNamespace(dataset=source, model=tmp_path, output=out, tokens_file=None, workers=1,
                              verify_rows=1, shuffle_seed=None, max_length=4096, verify_intervention_audio=aligned))
    assert "packing 后监督位置一致" in capsys.readouterr().out
    saved = datasets.load_from_disk(str(out))
    assert saved[0]["history_intervention"] is None
    assert saved[2]["history_intervention"] == changed["history_intervention"]
    assert saved[2]["length"] == len(template.encode(changed)["input_ids"]) != saved[0]["length"]
    summary = json.loads((out / "fourth_cache.json").read_text(encoding="utf-8"))
    assert (summary["intervention_rows"], summary["masked_turns"], summary["over_limit"]) == (1, masks, 0)
    assert json.loads((out / "check.jsonl").read_text(encoding="utf-8").splitlines()[0]) == changed
    if aligned:
        assert summary["verified_intervention_rows"] == 1 and summary["format"] == 3
        assert summary["verify_intervention_audio"]
        monkeypatch.setattr("importlib.metadata.version", lambda name: "3.14.2")
        manifest = out / "fourth_cache.json"
        check_cache_manifest(manifest, out / "tokens.txt")
        for update, reason in [({"verified_intervention_rows": 0}, "预检行数"),
                               ({"tokens": list(reversed(summary["tokens"]))}, "协议 token"),
                               ({"tokenizers": "other"}, "tokenizers")]:
            manifest.write_text(json.dumps(dict(summary, **update)), encoding="utf-8")
            with pytest.raises(ValueError, match=reason):
                check_cache_manifest(manifest, out / "tokens.txt")


def test_cached_launch_requires_history_and_runs_one_epoch(tmp_path):
    from Fourth.tests.test_training_launchers import find_bash
    shutil.copy(FOURTH / "SFT-Scripts" / "train_sft.sh", tmp_path)
    (tmp_path / "model").mkdir()
    folder = tmp_path / "cache"
    folder.mkdir()
    for name in ("check.jsonl", "tokens.txt", "dataset_info.json", "state.json"):
        (folder / name).touch()
    (folder / "fourth_cache.json").write_text('{"intervention_rows": 1}', encoding="utf-8")
    run = subprocess.run([find_bash(), "-c", """
python3() { echo "history=$OMNICOMMIT_REQUIRE_HISTORY"; echo "$*"; }
export -f python3
bash train_sft.sh model cache out --gpu-ids 0,1,2,3
"""], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    assert "history=1" in run.stdout and "--strict true" in run.stdout
    assert "--max_epochs 1 " in run.stdout and "--cached_dataset cache" in run.stdout
