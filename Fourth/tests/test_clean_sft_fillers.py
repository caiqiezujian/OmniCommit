"""训练集清理只改可确认的犹豫音，索引与原训练协议仍能逐行校验。"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
SCRIPT = FOURTH / "Data-Scripts/clean_sft_fillers.py"
sys.path.insert(0, str(FOURTH))
from fourth_asr.chunk_refs import encode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.sft_fillers import POLICY, inspect_row
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS


def example(parts, filename="/data/not-opened.wav", closed=True):
    messages = [dict(role="system", content=FOCUSED_SPEAKER_DIGITS)]
    events, refs = [], []
    for i, text in enumerate(parts, 1):
        reply = DIRECT+text if text is not None else WAIT
        messages.extend([dict(role="user", content="<audio>"), dict(role="assistant", content=reply)])
        refs.append(encode_chunk_ref(str(filename), i-1, i, 1))
        if SPK_CHANGE in reply:
            events.append(dict(turn=i, kind="speaker_change"))
    if closed:
        messages.extend([dict(role="user", content=EOS), dict(role="assistant", content=WAIT)])
    n = len(parts)
    events.append(dict(turn=n, kind="audio_end" if closed else "annotation_end"))
    recast = dict(source_audio=str(filename), chunk_ms=1000, merged_units=0, events=events,
                  source_frames=n*16000, supervised_frames=n*16000)
    return dict(audios=refs, messages=messages, recast=recast)


def suggestions(parts, langs=None, **extra):
    row = example(parts)
    index = dict(turn_languages=langs, **extra)
    return {p["turn"]: p["after"] for p in inspect_row(row, index) if p["before"] != p["after"]}


@pytest.mark.parametrize("text, expected", [
    ("呃，我觉得可以。", "我觉得可以。"),
    ("好的，呃，明天再说。", "好的，明天再说。"),
    ("呃呃，呃，我们继续吧。", "我们继续吧。"),
    ("Um, I agree.", "I agree."),
    ("I, um, think so.", "I think so."),
    ("We uh need time.", "We need time."),
    ("Well, um, we like it.", "Well, we like it."),
    ("  Umm, we should continue.", "  we should continue."),
    ("Uh, uh, I think so.", "I think so."),
])
def test_likely_pause(text, expected):
    assert suggestions([text]) == {1: DIRECT+expected}


@pytest.mark.parametrize("text", [
    "嗯，我同意。", "嗯？", "啊，原来是你！", "然后点那个按钮，就是这里。",
    "医生说他在打呃。", "呃逆是常见症状。", "呃，我想这个词叫作动词。", "呃？",
    "这就是“呃，明白了”的含义。", "I like it, you know.", "The album has a number.",
    "uh-huh, I see.", "UH, we are here.", "The layer is 50 um thick.", "I say um a lot.",
    "Um 8 Uhr beginnt die Sitzung.", "um livro", "I wrote 'um' twice.", "um,",
    "We met at UM today.", "This is um.com.", "The word um is a filler.", "Um, um.",
    "Ich will um fünf Uhr kommen.", "Was ist um 10 Uhr?", "We meet um 8 Uhr.",
    "We use um as a unit.", "I use a um filter.", "呃，是在说这个呃字吗？",
])
def test_protect_lexical_ambiguous_or_final(text):
    assert not suggestions([text])


def test_language_boundaries_and_tagged_terminology():
    assert not suggestions(["Um, I agree."], ["pt"])
    assert not suggestions(["We meet um acht Uhr."], ["de"])
    assert not suggestions(["We meet um acht Uhr."], ["en"])
    assert not suggestions(["Um, tomorrow."], ["fr"])
    assert suggestions(["Um, tomorrow."], ["en-US"]) == {1: DIRECT+"tomorrow."}
    assert not suggestions(["Um, I agree."], ["en"], term="Um")
    assert not suggestions(["呃，我同意。"], ["ja"])
    assert not suggestions(["vol", "um", "e"], ["en"]*3)
    assert not suggestions(["um", None, "brella"], ["en", None, "en"])
    assert not suggestions(["I", " um, ", "agree."], ["en"]*3)
    assert not suggestions(["呃", "逆怎么治疗？"])
    assert not suggestions(["呃", "，明天再说。"])
    assert not suggestions(["呃，", None, "嗯。"])
    assert not suggestions(["呃，", SPK_CHANGE+"明天见。"])
    assert not suggestions(["是的。", SPK_CHANGE+"呃，", "明天见。"])
    assert not suggestions(["前面。"+SPK_CHANGE+"Um, I agree."])
    assert suggestions(["Yes.", SPK_CHANGE+"呃，我来。"]) == {2: DIRECT+SPK_CHANGE+"我来。"}
    row = example(["Um, we agree."])
    row["history_intervention"] = {}
    assert not inspect_row(row)[0]["hits"][0]["remove"]


def dump(path, rows):
    path.write_bytes(b"\n".join(json.dumps(r, ensure_ascii=False).encode("utf-8") for r in rows))


def load(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def cli(stage, train, *args, workers=1, ok=True):
    result = subprocess.run([sys.executable, SCRIPT, stage, train, "--workers", str(workers), *args],
                            cwd=train.parent, capture_output=True, timeout=60)
    assert (result.returncode == 0) == ok, (result.stdout, result.stderr)


def fixture_train(root, indexed=True, copies=1):
    train = root / "train.jsonl"
    path = root / "input.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(bytes(4 * 32000))
    rows = [example(["呃，", None, "我同意。", SPK_CHANGE+"Um, I agree."], path, closed=False),
            example(["嗯，", "然后我们出发。", "就是那个地方。", None], path),
            example(["We um agree.", None, "Uh, I see.", "呃。"], path)]
    dump(train, rows*copies)
    if indexed:
        entries = []
        for i, raw in enumerate(train.read_bytes().splitlines()):
            langs = [["zh", None, "zh", "en"], ["zh", "zh", "zh", None], ["en", None, "en", "zh"]][i % 3]
            entries.append(dict(source="main", timestamp_line=i+1, turn_languages=langs,
                                train_sha256=hashlib.sha256(raw).hexdigest()))
        dump(root / "turns.jsonl", entries)
    return train


def test_two_steps_real_audio_and_index(tmp_path):
    train = fixture_train(tmp_path, copies=24)
    index = tmp_path / "turns.jsonl"
    original, original_meta = train.read_bytes(), index.read_bytes()
    review, out = tmp_path / "train.fillers", tmp_path / "v5/train.jsonl"
    cli("scan", train, workers=2)
    assert not out.exists() and (review / "examples.txt").stat().st_size
    summary = json.loads((review / "summary.json").read_bytes())
    assert (summary["rows"], summary["remove_turns"], summary["to_wait"]) == (72, 96, 24)
    assert summary["review_words"]["嗯"] == 24 and summary["remove_words"]["um"] == 48
    assert all(not m["apply"] for m in load(review / "review.jsonl"))
    proposal = load(review / "remove.jsonl")
    assert proposal[0]["next"] == "我同意。" and proposal[0]["after"] == WAIT
    proposal[0]["apply"] = False
    dump(review / "remove.jsonl", proposal)
    cli("clean", train, "--output", out, workers=2)
    assert train.read_bytes() == original and index.read_bytes() == original_meta
    output = load(out)
    meta = load(out.with_name("turns.jsonl"))
    assert len(output) == len(meta) == len(load(train)) == 72
    assert output[0]["messages"][2]["content"] == DIRECT+"呃，"
    assert output[0]["messages"][8]["content"] == DIRECT+SPK_CHANGE+"I agree."
    assert output[3]["messages"][2]["content"] == WAIT
    assert meta[3]["turn_languages"] == [None, None, "zh", "en"]
    assert out.read_bytes().splitlines()[1] == original.splitlines()[1]
    assert out.with_name("turns.jsonl").read_bytes().splitlines()[1] == original_meta.splitlines()[1]
    assert read_tokens(out.with_name("token.txt")) == read_tokens(str(out)+".tokens.txt")
    for row, before, entry, raw in zip(output, load(train), meta, out.read_bytes().splitlines()):
        assert row["audios"] == before["audios"] and row["recast"] == before["recast"]
        assert row["messages"][0] == before["messages"][0]
        assert row["messages"][1::2] == before["messages"][1::2]
        assert entry["train_sha256"] == hashlib.sha256(raw).hexdigest()
        validate_row(row, POLICY.tokens, decode=True)
    cli("clean", train, "-o", out, ok=False)


def test_keep_standalone_preserves_action_sequence(tmp_path):
    train = fixture_train(tmp_path)
    out = tmp_path / "clean/train.jsonl"
    cli("scan", train)
    cli("clean", train, "--output", out, "--keep-standalone")
    original, cleaned = load(train), load(out)
    for before, after in zip(original, cleaned):
        assert [m["content"] == WAIT for m in before["messages"]] == [m["content"] == WAIT for m in after["messages"]]
    assert cleaned[0]["messages"][2]["content"] == DIRECT+"呃，"
    assert cleaned[0]["messages"][8]["content"] == DIRECT+SPK_CHANGE+"I agree."
    assert json.loads(Path(str(out)+".fillers.json").read_bytes())["to_wait"] == 0


def test_no_index_keep_word_and_custom_output(tmp_path):
    train = fixture_train(tmp_path, indexed=False)
    folder = tmp_path / "review"
    cli("scan", train, "--review-dir", folder)
    out = tmp_path / "train_clean.jsonl"
    cli("clean", train, "--review-dir", folder, "--output", out, "--keep", "UM")
    output = load(out)
    assert output[0]["messages"][2]["content"] == WAIT
    assert output[0]["messages"][8]["content"] == DIRECT+SPK_CHANGE+"Um, I agree."
    assert output[2]["messages"][2]["content"] == DIRECT+"We um agree."
    assert output[2]["messages"][6]["content"] == DIRECT+"I see."
    assert not Path(str(out)+".turns.jsonl").exists()


@pytest.mark.parametrize("damage", ["unrelated_row", "meta", "edit_plan", "truncated_plan", "reorder", "bad_index"])
def test_mismatch_does_not_publish(tmp_path, damage):
    train = fixture_train(tmp_path)
    index = tmp_path / "turns.jsonl"
    if damage == "bad_index":
        dump(index, load(index)[1:])
        cli("scan", train, ok=False)
        assert not (tmp_path / "train.fillers/summary.json").exists()
        return
    cli("scan", train)
    plan = tmp_path / "train.fillers/remove.jsonl"
    if damage == "unrelated_row":
        train.write_bytes(train.read_bytes().replace("那个地方".encode(), "那个位置".encode()))
    elif damage == "meta":
        index.write_bytes(index.read_bytes()+b"\n")
    else:
        actions = load(plan)
        if damage == "edit_plan":
            actions[0]["after"] = DIRECT+"意外输入"
        elif damage == "truncated_plan":
            actions.pop()
        else:
            actions.reverse()
        dump(plan, actions)
    out = tmp_path / "new/train.jsonl"
    cli("clean", train, "-o", out, ok=False)
    assert not out.exists()
    assert not out.with_name("turns.jsonl").exists()
    assert not out.with_name("token.txt").exists()
