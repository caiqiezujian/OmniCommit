"""The same v3 loss mask must survive fast preflight, SWIFT, Arrow and packing."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_history_supervision import Base, audit, cache, recording, template
from fourth_asr.history_intervention import mask_history_text, validate_intervention
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import check_cache_manifest, validate_row
from fourth_asr.training_prompt import SPEAKER_DIGITS


def sample(mode):
    row = recording()
    row["messages"][0]["content"] = SPEAKER_DIGITS
    token = mode == "token"
    row["messages"][4]["content"] = DIRECT + ("안好요" if token else "明天")
    row["messages"][8]["content"] = DIRECT + ("아홉시" if token else "九点。")
    row["history_intervention"] = dict(
        version=3, mode=mode, source_lang="ko", target_lang="zh", train_line=42, timestamp_line=17,
        masked_turns=[2] if token else [2, 4], recovery_turn=4 if token else 6,
        token_offset=1 if token else -1, token_id=ord("好") + 100 if token else -1,
        original_token_id=ord("녕") + 100 if token else -1)
    return row


def counter_for(template):
    counter = cache.LengthCounter(template, template.tokenizer)
    counter.audio_token_count = lambda n, longest: 7
    return counter


@pytest.mark.parametrize("mode", ["token", "sentence", "paragraph"])
@pytest.mark.parametrize("weights", [True, False])
def test_v3_supervision_matches_expected_positions(template, mode, weights):
    row = sample(mode)
    meta = row["history_intervention"]
    closed = deepcopy(row)
    closed["messages"].extend([dict(role="user", content=EOS), dict(role="assistant", content=WAIT)])
    validate_row(closed)
    template.weights = weights
    result = template.encode(row)
    expected = template.encode({k: row[k] for k in ("messages", "audios")})
    ids = expected["input_ids"]
    start = ids.index(100 + ord("안" if mode == "token" else "明"))
    if mode == "token":
        positions = [start + 1]
    else:
        second = ids.index(100 + ord("九"))
        positions = [start, start + 1, second, second + 1, second + 2]
    for i in positions:
        expected["labels"][i] = -100
        if weights:
            expected["loss_scale"][i] = 0.0
    assert result == expected  # Including protocol, WAIT, unchanged suffix and recovery.
    assert audit.check_assistant_turns(row["messages"], result, template.tokenizer,
                                       intervention=meta) == len(positions)
    assert counter_for(template).count(row, verify=True) == len(ids)
    if mode == "token":
        result["labels"][start + 2] = -100
        with pytest.raises(ValueError, match="masked or changed"):
            audit.check_assistant_turns(row["messages"], result, template.tokenizer, intervention=meta)


@pytest.mark.parametrize("update", [
    {"version": 4}, {"extra": True}, {"mode": "word"}, {"mode": "paragraph"},
    {"token_offset": True}, {"original_token_id": 100 + ord("好")}, {"train_line": 0},
    {"recovery_turn": 6}, {"masked_turns": [2, 3]}, {"mode": "sentence"},
])
def test_v3_bad_metadata_is_rejected(template, update):
    row = sample("token")
    row["history_intervention"].update(update)
    with pytest.raises(ValueError, match="train_line="):
        template.encode(row)


@pytest.mark.parametrize("turn", [2, 4, 6])
def test_v3_forbids_changes_in_any_modified_or_recovery_turn(template, turn):
    row = sample("paragraph")
    msg = row["messages"][turn * 2]
    msg["content"] = msg["content"].replace(DIRECT, DIRECT + SPK_CHANGE)
    with pytest.raises(ValueError, match="change speakers"):
        template.encode(row)


def test_v3_turn_limits_and_wait_supervision(template):
    meta = sample("paragraph")["history_intervention"]
    replies = [DIRECT + "好"] * 34
    for n in [4, 32]:
        turns = list(range(1, n + 1))
        assert validate_intervention(dict(meta, masked_turns=turns, recovery_turn=n+1), replies, 34) == turns
    with pytest.raises(ValueError):
        validate_intervention(dict(meta, masked_turns=list(range(1, 34)), recovery_turn=34), replies, 34)
    row = sample("paragraph")
    replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    row.pop("history_intervention")
    encoded = Base().encode(row)
    encoded["labels"][encoded["input_ids"].index(template.tokenizer.convert_tokens_to_ids(WAIT))] = -100
    before = deepcopy(encoded)
    with pytest.raises(ValueError, match="turn 3"):
        mask_history_text(encoded, template.tokenizer, replies, [2, 4], meta=meta)
    assert encoded == before


@pytest.mark.parametrize("offset, token, reason", [(2, "요", "following text token"), (1, "错", "token_id")])
def test_v3_cpu_preflight_and_training_reject_wrong_token(template, offset, token, reason):
    row = sample("token")
    row["history_intervention"].update(token_offset=offset, token_id=ord(token) + 100)
    with pytest.raises(ValueError, match=reason):
        counter_for(template).count(row)
    with pytest.raises(ValueError, match=reason):
        template.encode(row)


@pytest.mark.parametrize("sidecar", [False, True])
def test_mixed_v3_arrow_masks_survive_cache_reader_and_launcher(tmp_path, template, monkeypatch, sidecar):
    datasets = pytest.importorskip("datasets")
    plain = sample("token")
    plain.pop("history_intervention")
    modes = {"token": 1, "sentence": 1, "paragraph": 1}
    rows = [plain, *map(sample, modes)]
    path = tmp_path / "train.jsonl"
    lines = [(json.dumps(row) + "\n").encode() for row in rows]
    path.write_bytes(b"".join(lines))
    Path(str(path) + ".tokens.txt").write_text("\n".join([WAIT, DIRECT, SPK_CHANGE]), encoding="utf-8")
    if sidecar:
        stats = dict(output_jsonl=str(path.resolve()), alignment_version=3, train_rows=4, intervention_rows=3,
                     masked_turns=5, by_mode=modes, first_intervention_offset=len(lines[0]), first_plain_offset=0)
        (tmp_path / "intervention_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    monkeypatch.setattr(cache, "version", lambda name: "3.14.2")
    monkeypatch.setattr(cache, "load_counter", lambda *args: counter_for(template))
    monkeypatch.setitem(sys.modules, "swift.llm.infer", SimpleNamespace(
        get_cached_dataset=lambda args: ([datasets.load_from_disk(args.cached_dataset[0])], [])))
    output = tmp_path / "packed"
    cache.run(SimpleNamespace(dataset=path, model=tmp_path, output=output, tokens_file=None, workers=1,
                              verify_rows=1, shuffle_seed=None, max_length=4096))
    saved = datasets.load_from_disk(str(output))
    for index, row in enumerate(rows):
        assert saved[index]["history_intervention"] == row.get("history_intervention")
        assert template.encode(saved[index]) == template.encode(row)
    manifest = output / "fourth_cache.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    assert report["format"] == 4 and report["by_mode"] == modes
    assert report["verified_intervention_rows"] == 3 and report["masked_turns"] == 5
    monkeypatch.setattr("importlib.metadata.version", lambda name: "3.14.2")
    check_cache_manifest(manifest, output / "tokens.txt")
    for update in (dict(masked_turns=3), dict(by_mode=dict(modes, token=2)), dict(verified_intervention_rows=2)):
        manifest.write_text(json.dumps(dict(report, **update)), encoding="utf-8")
        with pytest.raises(ValueError):
            check_cache_manifest(manifest, output / "tokens.txt")
