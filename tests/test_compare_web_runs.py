"""Offline Web comparisons use source-time boundaries and exact model outputs."""
import json
from pathlib import Path
import runpy

import pytest


main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/compare_web_runs.py"))["main"]


def write_run(path, replies, *, start=120, chunk=1, window=60, candidate=None, **meta):
    path.mkdir()
    session = dict(session_id=path.name, source_kind="file", source_id="abc", source_file="同名.wav",
                   chunk_seconds=chunk, window_seconds=window, discard_seconds=window - 10,
                   model_path="model", system_prompt="prompt")
    session.update(meta)
    (path / "session.json").write_text(json.dumps(session), encoding="utf-8")
    with (path / "trace.jsonl").open("w", encoding="utf-8") as trace:
        for i, text in enumerate([*replies, "<|WAIT|>"]):
            end = i == len(replies)
            row = dict(session_id=path.name, turn=i + 1, event="end_of_audio" if end else "audio", text=text,
                       action="WAIT" if text == "<|WAIT|>" else "DIRECT",
                       source_start_seconds=start + i * chunk, source_end_seconds=start + (i + int(not end)) * chunk,
                       diagnostics=dict(history_start_seconds=max(0, i * chunk - window),
                                        history_end_seconds=i * chunk, history_turns=min(i, window // chunk),
                                        flags=["示例"], prompt_tokens=123, num_cached_tokens=45))
            if candidate is not None and not i:
                row.update(action=None, truncation={"candidate_text": candidate})
            trace.write(json.dumps(row) + "\n")
    return str(path)


def test_first_raw_difference_with_history_and_neighbours(tmp_path, capsys):
    same = ["<|WAIT|>"] * 50
    a = write_run(tmp_path / "A", [*same, "<|DIRECT|>甲 ", "后", "再后"])
    b = write_run(tmp_path / "B", [*same, "<|DIRECT|>甲", "后", "也不同"], window=45)
    main([a, b, "--context", "1"])
    out = capsys.readouterr().out
    assert "60/50" in out and "45/35" in out and "首次" in out
    assert out.count("> 第 51 轮 音频 170–171 秒") == 2
    assert '"<|DIRECT|>甲 "' in out and '"<|DIRECT|>甲"' in out
    assert "历史 0–50 秒" in out and "历史 5–50 秒" in out and "123/45" in out
    assert "第 50 轮" in out and "第 52 轮" in out and "第 53 轮" not in out


@pytest.mark.parametrize("change", [{"chunk": 2}, {"start": 121}])
def test_different_grids_require_absolute_time(tmp_path, capsys, change):
    a = write_run(tmp_path / "A", ["甲", "乙", "丙"])
    b = write_run(tmp_path / "B", ["另一段", "后续", "结尾"], **change)
    with pytest.raises(SystemExit):
        main([a, b])
    assert "--at" in capsys.readouterr().err
    main([a, b, "--at", "122", "--context", "0"])
    out = capsys.readouterr().out
    assert "A > 第 2 轮" in out and "B > 第 1 轮" in out
    assert "首次" not in out and "后续" not in out
    with pytest.raises(SystemExit):
        main([a, b, "--at", "1"])


@pytest.mark.parametrize("change", [{"source_id": "different"}, {"source_id": ""},
                                    {"source_kind": "system"}, {"decode_policy": "http"},
                                    {"session_id": "wrong-trace"}])
def test_reject_unmatched_sessions_even_with_at(tmp_path, change):
    a = write_run(tmp_path / "A", ["甲"])
    b = write_run(tmp_path / "B", ["乙"], **change)
    with pytest.raises(SystemExit) as exc:
        main([a, b, "--at", "120"])
    assert exc.value.code == 2


def test_candidates_and_equal_recordings(tmp_path, capsys):
    a = write_run(tmp_path / "A", [""], candidate="甲")
    b = write_run(tmp_path / "B", [""], candidate="乙")
    main([a, a])
    assert "原始输出相同" in capsys.readouterr().out
    main([a, b])
    out = capsys.readouterr().out
    assert "首次" in out and "结束" in out and '截断候选（未提交）"乙"' in out


def test_token_candidates_are_compared_at_first_different_position(tmp_path, capsys):
    runs = []
    for name, token_id, text in [("A", 5, "안"), ("B", 9, "你")]:
        runs.append(write_run(tmp_path / name, ["相同", text]))
        path = tmp_path / name / "trace.jsonl"
        data = path.read_text("utf-8").splitlines()
        row = json.loads(data[1])
        row["diagnostics"]["tokens"] = [
            {"id": 1, "text": "<|DIRECT|>"},
            {"id": token_id, "text": text, "top": [{"text": text, "logprob": -0.25}]}]
        data[1] = json.dumps(row)
        path.write_text("\n".join(data), encoding="utf-8")
    main(runs)
    out = capsys.readouterr().out
    assert "第 2 个 token" in out and '"안" -0.2500' in out and '"你" -0.2500' in out
