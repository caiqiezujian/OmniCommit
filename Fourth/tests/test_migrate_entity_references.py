"""实体提示迁移不复用旧 assistant 答案，也不改变音频或训练动作。"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH / "Data-Scripts"), str(FOURTH / "tests")]
import migrate_entity_references as migration
from test_clean_sft_fillers import example
from test_packing_cache import cache, Template, Tokenizer
from fourth_asr.protocol import SPK_CHANGE
from fourth_asr.sft_checks import validate_row, read_tokens
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS, FOCUSED_SPEAKER_DIGITS

HINT = "Entity Reference: 香槟, Champagne, blanc de blancs\n<audio>"
OTHER = "Entity Reference: noir, 黑后, 法语, Mourvèdre\n<audio>"


def hint(row, t=1, content=HINT):
    row["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
    row["messages"][2*t-1]["content"] = content
    return row


def dump(path, rows):
    path.write_bytes(b"\r\n".join(json.dumps(r, ensure_ascii=False).encode() for r in rows))
    return path


def read(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def execute(old, train, out, *, workers=1, ok=True):
    result = subprocess.run([sys.executable, FOURTH / "Data-Scripts/migrate_entity_references.py",
                             old, train, "-o", out, "--workers", str(workers)],
                            capture_output=True, cwd=old.parent, timeout=60)
    assert (result.returncode == 0) == ok, (result.stdout, result.stderr)


def test_update_all_prompts_but_only_move_matching_hints(tmp_path):
    old = [hint(example(["旧术语"], "/a/term_1.wav")),
           hint(hint(example(["呃，我有香槟。", None, SPK_CHANGE+"黑后。"], "/b/t.wav")), 3, OTHER)]
    new = [example(["我有香槟。", None, SPK_CHANGE+"黑后，"], "/b/t.wav"),
           example(["新术语"], "/c/term_1.wav"), example([None, None], "/d/silence.wav")]
    # 多批及乱序，验证按新文件顺序发布。
    for i in range(72):
        old.append(hint(example(["Hi."], f"/e/{i}.wav")))
        new.append(example(["Hi."], f"/e/{71-i}.wav"))
    old_path = dump(tmp_path / "old.jsonl", old)
    latest = dump(tmp_path / "train.jsonl", new)
    index = dump(tmp_path / "turns.jsonl", [dict(train_sha256=sha256(line).hexdigest(), timestamp_line=i)
        for i, line in enumerate(latest.read_bytes().splitlines(), 1)])
    snapshots = {p: p.read_bytes() for p in [old_path, latest, index]}
    output = tmp_path / "migrated/train.jsonl"
    execute(old_path, latest, output, workers=2)
    assert all(p.read_bytes() == before for p, before in snapshots.items())
    result = read(output)
    updated = read(output.with_name("turns.jsonl"))
    assert len(result) == len(new) == len(updated)
    assert result[0]["messages"][1]["content"] == HINT
    assert result[0]["messages"][5]["content"] == OTHER
    assert result[1]["messages"][1]["content"] == "<audio>"
    assert result[2]["messages"][1::2] == new[2]["messages"][1::2]
    tokens = read_tokens(str(output)+".tokens.txt")
    assert tokens == read_tokens(output.with_name("token.txt"))
    for i, (row, base, info, line) in enumerate(zip(result, new, updated, output.read_bytes().splitlines()), 1):
        assert row["audios"] == base["audios"] and row["recast"] == base["recast"]
        assert row["messages"][2::2] == base["messages"][2::2]
        assert row["messages"][0]["content"] == ENTITY_SPEAKER_DIGITS
        assert info == dict(train_sha256=sha256(line).hexdigest(), timestamp_line=i)
        validate_row(row, tokens)
    report = json.loads(Path(str(output)+".entities.json").read_bytes())
    assert report["outcomes"] == {"exact": 72, "punctuation": 1, "filler": 1}
    assert report["missing_audio_rows"] == report["missing_audio_turns"] == 1
    assert report["first_hint_offset"] == 0
    assert report["train_rows"] == report["prompt_updated_rows"] == 75
    assert report["migrated_turns"] == 74
    execute(old_path, latest, output, ok=False)


@pytest.mark.parametrize("before,after,reason", [
    ("呃，", None, "action_changed"),
    ("酒", "水", "text_changed"),
    ("12.5%", "125%", "text_changed"),
    ("A"+SPK_CHANGE+"B", "AB", "speaker_changed"),
    ("A"+SPK_CHANGE+"BC", "AB"+SPK_CHANGE+"C", "text_changed"),
])
def test_unsafe_matches_preserve_clean_user_turn(before, after, reason):
    old = hint(example([before, "下文。"]))
    latest = example([after, "下文。"])
    original = deepcopy(latest)
    path, hints, _ = migration.extract(old)
    assert migration.attach(latest, path, json.loads(hints)) == [(1, 1, reason)]
    assert original == latest


def test_exact_time_instead_of_turn_number_and_existing_hint():
    from fourth_asr.chunk_refs import encode_chunk_ref
    old = hint(example(["a", None, "b"], "/same.wav"), 3)
    new = example(["a", "b"], "/same.wav")
    path, hints, _ = migration.extract(old)
    hints = json.loads(hints)
    assert migration.attach(new, path, hints) == [(3, None, "interval_changed")]
    new["audios"] = [encode_chunk_ref(path, 0, 2, 2), encode_chunk_ref(path, 2, 3, 1)]
    assert migration.attach(new, path, hints) == [(3, 2, "exact")]
    assert new["messages"][3]["content"] == HINT
    assert migration.attach(new, path, hints) == [(3, 2, "already_present")]
    hint(new, 2, OTHER)
    assert migration.attach(new, path, hints) == [(3, 2, "existing_conflict")]
    assert new["messages"][3]["content"] == OTHER


def test_duplicate_path_no_index_and_rejection(tmp_path):
    old = dump(tmp_path / "old.jsonl", [hint(example(["香槟"])), hint(example(["香槟"]), 1, OTHER)])
    train = dump(tmp_path / "new.jsonl", [example(["香槟"])])
    out = tmp_path / "output.jsonl"
    execute(old, train, out)
    assert read(out)[0]["messages"][1]["content"] == "<audio>"
    assert json.loads(Path(str(out)+".entities.json").read_bytes())["duplicate_paths"] == 1
    assert not Path(str(out)+".turns.jsonl").exists()
    execute(old, train, train, ok=False)
    assert read(train) == [example(["香槟"])]


@pytest.mark.parametrize("damage", ["no_hint", "bad_prefix", "bad_index"])
def test_bad_input_no_partial_files(tmp_path, damage):
    row = example(["香槟"])
    train = dump(tmp_path / "train.jsonl", [row])
    if damage == "bad_prefix":
        hint(row, content="Entity Reference: X\n<audio><audio>")
    if damage == "bad_index":
        hint(row)
        dump(tmp_path / "turns.jsonl", [dict(train_sha256="wrong")])
    old = dump(tmp_path / "old.jsonl", [row])
    out = tmp_path / "out/train.jsonl"
    execute(old, train, out, ok=False)
    assert not out.exists() and not out.with_name("turns.jsonl").exists()
    assert not Path(str(out)+".tokens.txt").exists()


class HintTemplate(Template):
    def encode(self, row, return_length=False):
        # 模拟原生 chat 模板，将用户轮的提示前缀与音频标记分别编码。
        values = []
        for message in row["messages"]:
            content = message["content"]
            if content.startswith("Entity Reference: "):
                prefix, marker = content.split("\n")
                values.append(dict(message, content=prefix+"\n"))
                message = dict(message, content=marker)
            values.append(message)
        return super().encode(dict(row, messages=values), return_length=return_length)


def test_cache_includes_prefix_and_matches_native():
    row = hint(example(["正文", "后面"]))
    plain = deepcopy(row)
    plain["messages"][1]["content"] = "<audio>"
    counter = cache.LengthCounter(HintTemplate(), Tokenizer())
    assert counter.count(row, verify=True) > counter.count(plain, verify=True)
    assert cache.cache_row(row, 20)["messages"][1]["content"] == HINT
    row["messages"][0]["content"] = FOCUSED_SPEAKER_DIGITS
    with pytest.raises(ValueError):
        validate_row(row)
    with pytest.raises(ValueError):
        counter.count(row)
    for bad in ("Entity Reference: \n<audio>", "Entity Reference: X<|WAIT|>\n<audio>", "hello<audio>"):
        hint(row, content=bad)
        with pytest.raises(ValueError):
            counter.count(row)
        with pytest.raises(ValueError):
            validate_row(row)
