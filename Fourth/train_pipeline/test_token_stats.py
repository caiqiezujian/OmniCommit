"""Check assistant-token accounting with a tiny offline BPE vocabulary."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
tokenizers = pytest.importorskip("tokenizers")

import token_stats

from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS


@pytest.fixture
def paths(tmp_path):
    # One BPE token for 你好, one per space. The script registers the protocol.
    vocab = {"?": 0, "你": 1, "好": 2, "你好": 3, " ": 4, "A": 5, "B": 6}
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.BPE(vocab, [("你", "好")], unk_token="?")
    )
    model = tmp_path / "model"
    model.mkdir()
    tokenizer.save(str(model / "tokenizer.json"))
    train = tmp_path / "train.jsonl"
    (tmp_path / "train.jsonl.tokens.txt").write_text(
        f"{WAIT}\n{DIRECT}\n{SPK_CHANGE}\n", encoding="utf-8"
    )
    return train, model


def _row(*replies, closed=False, history=None):
    messages = [{"role": "system", "content": ENTITY_SPEAKER_DIGITS}]
    for i, reply in enumerate(replies):
        user = "<audio>" if i else "Entity Reference: 你好, A\n<audio>"
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": reply})
    if closed:
        messages.append({"role": "user", "content": EOS})
        messages.append({"role": "assistant", "content": WAIT})
    row = {"audios": ["unavailable.wav"] * len(replies), "messages": messages}
    if history:
        row["history_intervention"] = history
    return json.dumps(row, ensure_ascii=False).encode("utf-8")


def test_parallel_byte_ranges_and_weight_shares(paths):
    train, model = paths
    data = b"\r\n".join(
        [
            _row(WAIT, WAIT, closed=True),
            _row(DIRECT + "你好 ", WAIT, DIRECT + SPK_CHANGE + "A" + SPK_CHANGE + " B"),
            _row(DIRECT + "你" + SPK_CHANGE + "好", closed=True),
        ]
    )
    train.write_bytes(data)  # No terminal newline.
    counts = token_stats.count_file(train, model, workers=2, block_bytes=113)
    assert counts == token_stats.count_file(train, model, workers=1)
    assert train.read_bytes() == data
    expected = {
        "rows": 3,
        "all_wait_rows": 1,
        "eos_wait": 2,
        "WAIT": 5,
        "DIRECT": 3,
        "SPK_CHANGE": 3,
        "text": 7,
        "change_rows": 2,
        "change_turns": 2,
        "prefix_changes": 1,
        "multi_change_turns": 1,
    }
    assert {k: counts[k] for k in expected} == expected
    scenarios = token_stats.weight_scenarios(counts)
    assert [s["weight"] for s in scenarios] == [1, 2, 3, 5]
    for scenario in scenarios:
        weighted = 3 * scenario["weight"]
        assert scenario["change_pct"] == pytest.approx(100 * weighted / (15 + weighted))


def test_history_masks_only_selected_body_tokens(paths):
    train, model = paths
    legacy = {
        "source_lang": "zh",
        "target_lang": "en",
        "masked_turns": [2],
        "recovery_turn": 4,
    }
    token = {
        "source_lang": "en",
        "target_lang": "zh",
        "masked_turns": [1],
        "recovery_turn": 2,
        "version": 3,
        "mode": "token",
        "train_line": 2,
        "timestamp_line": 3,
        "token_offset": 0,
        "token_id": 3,
        "original_token_id": 5,
    }
    train.write_bytes(
        b"\n".join(
            [
                _row(
                    DIRECT + "你",
                    DIRECT + SPK_CHANGE + "AB",
                    WAIT,
                    DIRECT + "好",
                    history=legacy,
                ),
                _row(DIRECT + "你好A", DIRECT + "B", history=token),
            ]
        )
    )
    counts = token_stats.count_file(train, model, workers=1)
    assert counts["masked_text"] == 3  # AB and just the merged 你好 token.
    assert counts["text"] == 4
    assert (counts["DIRECT"], counts["SPK_CHANGE"], counts["WAIT"]) == (5, 1, 1)


def test_invalid_reply_reports_utf8_byte_offset(paths):
    train, model = paths
    prefix = _row(DIRECT + "你好") + b"\n"
    train.write_bytes(prefix + _row(WAIT + "A") + b"\n")
    with pytest.raises(ValueError, match=rf"(?<!\d){len(prefix)}(?!\d)"):
        token_stats.count_file(train, model, workers=2, block_bytes=len(prefix))


def test_no_speaker_change(paths):
    train, model = paths
    train.write_bytes(_row(WAIT, WAIT) + b"\n")
    counts = token_stats.count_file(train, model, workers=1)
    assert counts["WAIT"] == 2 and counts["SPK_CHANGE"] == 0
    assert all(s["change_pct"] == 0 for s in token_stats.weight_scenarios(counts))
    summary = token_stats.summarize(counts, train, model, {})
    assert summary["details"]["direct_prefix_change_pct"] is None
    assert "无样本" in token_stats.report(summary)


def test_cli_auto_model_and_read_only_inputs(paths):
    train, model = paths
    train.write_bytes(_row(DIRECT + "你好" + SPK_CHANGE + "A", closed=True) + b"\n")
    cache = train.with_suffix(".cache")
    cache.mkdir()
    info = {
        "source": str(train),
        "source_size": train.stat().st_size,
        "source_mtime_ns": train.stat().st_mtime_ns,
        "hf_model": str(model),
        "rows": 1,
        "tokens": [WAIT, DIRECT, SPK_CHANGE],
        "over_limit": 0,
        "length_limit": 4096,
    }
    manifest = cache / "fourth_cache.json"
    manifest.write_text(json.dumps(info), encoding="utf-8")
    original = {
        p: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in train.parent.rglob("*")
        if p.is_file()
    }
    out = train.parent / "report"
    cmd = [
        sys.executable,
        "-B",
        str(HERE / "token_stats.py"),
        "--workers",
        "32",
        "--train",
        str(train),
        "--output-dir",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    assert all(
        (p.read_bytes(), p.stat().st_mtime_ns) == values
        for p, values in original.items()
    )
    assert set(cache.iterdir()) == {manifest}
    saved = (out / "summary.json").read_bytes()
    s = json.loads(saved)
    assert s["tokens"] == {"text": 2, "WAIT": 1, "DIRECT": 1, "SPK_CHANGE": 1}
    assert s["percent"]["SPK_CHANGE"] == 20
    assert s["details"]["internal_changes"] == 1
    assert s["details"]["audio_wait"] == 0
    assert s["weight_scenarios"][2]["total_increase_pct"] == 40
    assert "20.0000%" in (out / "report.md").read_text(encoding="utf-8")
    train.write_bytes(_row(WAIT))
    assert subprocess.run(cmd, check=False).returncode != 0
    assert (out / "summary.json").read_bytes() == saved
    subprocess.run([*cmd, "--model", str(model)], check=True)
    assert json.loads((out / "summary.json").read_bytes())["tokens"]["WAIT"] == 1
