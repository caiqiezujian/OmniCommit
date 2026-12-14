"""离线对比同一上传文件的两次 single_pass Web 转录。只读取 session.json 和 trace.jsonl。"""
import argparse
from dataclasses import dataclass
import json
from itertools import islice, zip_longest
import math
from pathlib import Path
import sys


@dataclass
class Turn:
    start: float
    end: float
    event: str
    reply: tuple
    line: str


def read_session(directory):
    meta = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    if meta.get("source_kind") != "file" or meta.get("decode_policy", "single_pass") != "single_pass":
        raise ValueError(f"{directory} 需要 single_pass 文件会话")
    if not isinstance(meta.get("source_id"), str) or not meta["source_id"].strip():
        raise ValueError(f"{directory} 缺少源文件指纹 source_id")
    return meta


def read_turns(directory, session_id):
    # Discard bulky per-token diagnostics as each line is read.
    with (directory / "trace.jsonl").open(encoding="utf-8") as trace:
        for line in trace:
            row = json.loads(line)
            if row.get("session_id", session_id) != session_id:
                raise ValueError(f"{directory} 的 trace.jsonl 与 session.json 会话编号不符")
            if row.get("type") == "error":
                raise ValueError(f"{directory} 记录了转录失败，详情见 trace.jsonl")
            start, end, event = row["source_start_seconds"], row["source_end_seconds"], row["event"]
            if not (0 <= start <= end < math.inf) or event not in ("audio", "end_of_audio"):
                raise ValueError(f"{directory} 含无效的原文件时间或事件")
            d = row.get("diagnostics") or {}
            candidate = (row.get("truncation") or {}).get("candidate_text")
            raw = json.dumps(row["text"], ensure_ascii=False)
            if candidate is not None:
                raw += " 截断候选（未提交）" + json.dumps(candidate, ensure_ascii=False)
            history = "–".join(str(round(d[k], 6)) if d.get(k) is not None else "?"
                               for k in ("history_start_seconds", "history_end_seconds"))
            counts = [d.get(k, row.get(k)) for k in ("prompt_tokens", "num_cached_tokens")]
            tokens = "/".join(str(n) if n is not None else "?" for n in counts)
            label = "结束" if event == "end_of_audio" else "音频"
            detail = (f"第 {row['turn']} 轮 {label} {round(start, 6)}–{round(end, 6)} 秒"
                      f"  {row['action'] or '-'} {raw}  历史 {history} 秒（{d.get('history_turns', '?')} 轮）"
                      f"  输入/缓存 {tokens}  " + " ".join(d.get("flags") or []))
            yield Turn(start, end, event, (row["action"], row["text"], candidate), detail.rstrip())


def locate(rows, at):
    for i, row in enumerate(rows):
        if row.event == "audio" and row.start <= at <= row.end:
            return i
    raise ValueError(f"原文件第 {at} 秒不在两次会话的共同录音范围内")


def show_token_difference(paths, indices):
    # Re-read only the selected rows. Keeping every candidate for an entire meeting is expensive.
    sequences = []
    for path, index in zip(paths, indices):
        with (path / "trace.jsonl").open(encoding="utf-8") as trace:
            row = json.loads(next(islice(trace, index, None)))
        sequence = row.get("diagnostics", {}).get("tokens")
        if not sequence:
            return
        sequences.append(sequence)
    for pos, pair in enumerate(zip_longest(*sequences), 1):
        if pair[0] and pair[1] and pair[0]["id"] == pair[1]["id"]:
            continue
        print(f"该轮首次生成不同的是第 {pos} 个 token")
        for name, token in zip("AB", pair):
            if token is None:
                print(name, "已结束")
                continue
            chosen = json.dumps(token.get("text"), ensure_ascii=False)
            print(name, f'选中 {chosen} (ID {token["id"]})')
            if token.get("top"):
                print("  候选及 logprob", "  ".join(
                    f'{json.dumps(t["text"], ensure_ascii=False)} {t["logprob"]:.4f}' for t in token["top"]))
        break


def compare(args):
    sessions = [read_session(path) for path in args.runs]
    a, b = sessions
    if a["source_id"] != b["source_id"]:
        raise ValueError("源文件指纹不同，无法对比")
    runs = [list(read_turns(path, meta["session_id"])) for path, meta in zip(args.runs, sessions)]
    if not all(runs):
        raise ValueError("缺少逐轮记录")
    for name, meta in zip("AB", sessions):
        filename = json.dumps(meta.get("source_file") or "", ensure_ascii=False)
        print(f"{name} {meta['session_id']}  {filename}  分块 {meta['chunk_seconds']} 秒"
              f"  窗口/丢弃 {meta.get('window_seconds')}/{meta.get('discard_seconds')} 秒")
    for key, label in (("model_path", "模型路径"), ("system_prompt", "系统提示词")):
        if a.get(key) != b.get(key):
            print(f"两次会话的{label}不同")
    left, right = runs
    if args.at is None:
        if (a["chunk_seconds"] != b["chunk_seconds"] or len(left) != len(right)
                or any((x.start, x.end, x.event) != (y.start, y.end, y.event) for x, y in zip(left, right))):
            raise ValueError("分块或原文件时间边界不同，请用 --at 秒数 分别查看两次会话")
        index = next((i for i, (x, y) in enumerate(zip(left, right)) if x.reply != y.reply), None)
        if index is None:
            print(f"已记录的 {len(left)} 轮动作和原始输出相同")
            return
        indices = [index, index]
        print("首次动作或原始输出差异")
    else:
        indices = [locate(rows, args.at) for rows in runs]
        print(f"定位原文件第 {args.at} 秒")
    print("音频区间为原文件时间，历史区间为会话内时间。> 标出定位轮次。")
    for name, rows, index in zip("AB", runs, indices):
        for i in range(max(0, index - args.context), min(len(rows), index + args.context + 1)):
            print(name, ">" if i == index else " ", rows[i].line)
    x, y = left[indices[0]], right[indices[1]]
    if (x.start, x.end, x.event) == (y.start, y.end, y.event):
        show_token_difference(args.runs, indices)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=2, type=Path, metavar="DIR", help="两次会话的日志目录")
    parser.add_argument("--at", type=float, metavar="SECOND", help="原文件秒数，恰在分块边界时显示前一轮")
    parser.add_argument("--context", type=int, default=2, metavar="N", help="前后各展示几轮，默认 2")
    args = parser.parse_args(argv)
    if args.context < 0:
        parser.error("--context 须为非负整数")
    try:
        compare(args)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
