#!/usr/bin/env python3
"""只读统计 Fourth train.jsonl 的 assistant 输出 Token 和换人标签加权占比。"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import orjson

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))

from fourth_asr.history_intervention import history_mask_span, validate_intervention
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT, get_protocol

ROOT = FOURTH / "datasets/1230/train_pipeline/v2"
TRAIN = ROOT / "final_with_hints/train.jsonl"
PROTOCOL = get_protocol("speaker")
CLASSES = ("text", "WAIT", "DIRECT", "SPK_CHANGE")


@lru_cache(maxsize=1)
def load_tokenizer(model):
    from tokenizers import Tokenizer

    path = model / "tokenizer.json"
    if not path.is_file():
        raise ValueError(f"找不到 {path}，请用 --model 指定缓存时的本地 HF 模型目录")
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    tok.add_special_tokens(list(PROTOCOL.tokens))
    ids = tuple(tok.token_to_id(t) for t in PROTOCOL.tokens)
    if (
        None in ids
        or len(set(ids)) != 3
        or tok.encode("".join(PROTOCOL.tokens), add_special_tokens=False).ids
        != list(ids)
        or tok.encode(WAIT, add_special_tokens=False).ids != [ids[0]]
    ):
        raise ValueError("WAIT、DIRECT、SPK_CHANGE 必须分别编码为三个不同的单 Token")
    return tok, ids


def count_row(row, counts, tokenizer, protocol_ids):
    messages, audios = row["messages"], row["audios"]
    if not isinstance(audios, list) or not audios or messages[0]["role"] != "system":
        raise ValueError("缺少音频引用或 system 消息")
    n = len(audios)
    if len(messages) not in (2 * n + 1, 2 * n + 3):
        raise ValueError("音频引用与消息轮数不符")
    meta = row.get("history_intervention")
    masked = (
        validate_intervention(meta, [m["content"] for m in messages[2::2]], n)
        if meta is not None
        else ()
    )
    wait_id, direct_id, change_id = protocol_ids
    waits = changes = 0
    for i in range(2, len(messages), 2):
        user, assistant = messages[i - 1], messages[i]
        if user["role"] != "user" or assistant["role"] != "assistant":
            raise ValueError("消息角色顺序异常")
        reply = assistant["content"]
        turn = i // 2
        if turn > n:
            if user["content"] != EOS or reply != WAIT:
                raise ValueError("结束轮应为 end_of_audio 和 WAIT")
            counts["eos_wait"] += 1
        if reply == WAIT:
            # 已验证独立 WAIT 为一个 Token。全 WAIT 行无需反复调用分词器。
            waits += 1
            continue
        PROTOCOL.parse_reply(reply)
        ids = tokenizer.encode(reply, add_special_tokens=False).ids
        events = ids.count(change_id)
        prefix = reply.startswith(DIRECT + SPK_CHANGE)
        if (
            len(ids) <= 1 + events
            or ids[0] != direct_id
            or ids.count(direct_id) != 1
            or wait_id in ids
            or events != reply.count(SPK_CHANGE)
            or (ids[1] == change_id) != prefix
        ):
            raise ValueError(f"第 {turn} 轮协议标签与分词结果不符")
        body = len(ids) - 1 - events
        if turn in masked:
            start, end = history_mask_span(ids, 1 + int(prefix), len(ids), meta, turn)
            if change_id in ids[start:end]:
                raise ValueError("历史干预不能屏蔽换人标签")
            counts["masked_text"] += end - start
            body -= end - start
        counts["text"] += body
        if events:
            changes += events
            counts["change_turns"] += 1
            counts["prefix_changes"] += int(prefix)
            counts["multi_change_turns"] += int(events > 1)
    direct = len(messages) // 2 - waits
    counts["rows"] += 1
    counts["DIRECT"] += direct
    counts["WAIT"] += waits
    counts["SPK_CHANGE"] += changes
    counts["change_rows"] += int(changes > 0)
    if not direct:
        counts["all_wait_rows"] += 1
        counts["all_wait_tokens"] += waits


def count_range(task):
    train, model, start, stop = task
    tokenizer, ids = load_tokenizer(model)
    counts = Counter()
    with train.open("rb") as stream:
        if start:
            stream.seek(start - 1)
            stream.readline()  # 只统计首字节落在 [start, stop) 的完整行
        while (offset := stream.tell()) < stop:
            try:
                count_row(orjson.loads(stream.readline()), counts, tokenizer, ids)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ValueError(f"{train} 字节偏移 {offset}，{exc}") from exc
    return counts


def count_file(train: Path, model: Path, workers: int, *, block_bytes=32 << 20):
    size = train.stat().st_size
    if min(size, workers, block_bytes) <= 0:
        raise ValueError("输入不能为空，进程数与分块字节数应为正数")
    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
    load_tokenizer(model)
    tasks = [
        (train, model, i, min(i + block_bytes, size))
        for i in range(0, size, block_bytes)
    ]
    workers = min(workers, len(tasks))
    if workers == 1:
        result = Counter()
        for task in tasks:
            result.update(count_range(task))
        return result
    # Linux 先加载一次分词器，子进程共享只读词表。传递偏移量，不搬运原始样本。
    ctx = multiprocessing.get_context("fork" if sys.platform == "linux" else "spawn")
    result = Counter()
    started = last = time.monotonic()
    with ctx.Pool(workers) as pool:
        for done, part in enumerate(pool.imap_unordered(count_range, tasks), 1):
            result.update(part)
            now = time.monotonic()
            if now - last >= 10 or done == len(tasks):
                last = now
                print(
                    f"[统计] {done:,}/{len(tasks):,} 块，{result['rows']:,} 行，"
                    f"{result['rows'] / (now - started):,.0f} 行/s",
                    flush=True,
                )
    return result


def pct(a, b):
    return 100 * a / b if b else None


def weight_scenarios(counts):
    total = sum(counts[k] for k in CLASSES)
    change = counts["SPK_CHANGE"]
    return [
        {
            "weight": w,
            "change_pct": pct(w * change, total + (w - 1) * change),
            "total_increase_pct": pct((w - 1) * change, total),
        }
        for w in (1, 2, 3, 5)
    ]


def resolve_model(train, model, stat):
    cache = train.with_suffix(".cache") / "fourth_cache.json"
    info = orjson.loads(cache.read_bytes()) if cache.is_file() else {}
    if info and (
        (info["source_size"], info["source_mtime_ns"])
        != (stat.st_size, stat.st_mtime_ns)
        or Path(info["source"]).resolve() != train
    ):
        if model is None:
            raise ValueError(
                "缓存信息与 train 不符，请检查文件或用 --model 显式指定 HF 目录"
            )
        info = {}
    inventory = Path(str(train) + ".tokens.txt")
    if inventory.exists() and inventory.read_text(
        encoding="utf-8-sig"
    ).splitlines() != list(PROTOCOL.tokens):
        raise ValueError(f"协议词表不符，{inventory}")
    if info and info["tokens"] != list(PROTOCOL.tokens):
        raise ValueError(f"缓存协议词表不符，{cache}")
    if model is None:
        if not info.get("hf_model"):
            raise ValueError(
                f"无法从 {cache} 读取 hf_model，请用 --model 指定本地 HF 目录"
            )
        model = Path(info["hf_model"])
    return model.resolve(), info


def summarize(counts, train, model, info):
    total = sum(counts[k] for k in CLASSES)
    if not total or (info and counts["rows"] != info["rows"]):
        raise ValueError("未统计到输出 Token 或行数与缓存不符")
    _, ids = load_tokenizer(model)
    details = {
        k: counts[k]
        for k in (
            "rows",
            "all_wait_rows",
            "all_wait_tokens",
            "eos_wait",
            "masked_text",
            "change_rows",
            "change_turns",
            "prefix_changes",
            "multi_change_turns",
        )
    }
    return {
        "train": str(train),
        "tokenizer": str(model / "tokenizer.json"),
        "protocol_ids": dict(zip(PROTOCOL.tokens, ids)),
        "cache": {
            k: info[k]
            for k in ("rows", "length_limit", "over_limit", "hf_model")
            if k in info
        },
        "total": total,
        "tokens": {k: counts[k] for k in CLASSES},
        "percent": {k: pct(counts[k], total) for k in CLASSES},
        "details": {
            **details,
            "audio_wait": counts["WAIT"] - counts["eos_wait"],
            "internal_changes": counts["SPK_CHANGE"] - counts["prefix_changes"],
            "change_row_pct": pct(counts["change_rows"], counts["rows"]),
            "direct_with_change_pct": pct(counts["change_turns"], counts["DIRECT"]),
            "direct_prefix_change_pct": pct(counts["prefix_changes"], counts["DIRECT"]),
            "change_pct_without_all_wait": pct(
                counts["SPK_CHANGE"], total - counts["all_wait_tokens"]
            ),
        },
        "weight_scenarios": weight_scenarios(counts),
    }


def percent(value):
    return "无样本" if value is None else f"{value:.4f}%"


def report(s):
    d = s["details"]
    lines = [
        "# Fourth 训练集输出 Token 占比",
        "",
        f"共 {d['rows']:,} 行，四类合计 {s['total']:,} 个 Token。全 WAIT 共 {d['all_wait_rows']:,} 行。",
        "只统计 assistant 的输出内容。排除系统提示、用户热词、音频占位符、ChatML 包装和被屏蔽的历史正文。",
        "",
        "| 类别 | Token 数 | 占比 |",
        "|---|---:|---:|",
    ]
    for k in CLASSES:
        lines.append(
            f"| {'正文（含标点）' if k == 'text' else k} | {s['tokens'][k]:,} | {percent(s['percent'][k])} |"
        )
    lines += [
        "",
        f"- WAIT 中音频轮 {d['audio_wait']:,} 个，纯文本结束轮 {d['eos_wait']:,} 个。历史干预屏蔽正文 {d['masked_text']:,} 个。",
        f"- 含切换标签 {d['change_rows']:,} 行（{percent(d['change_row_pct'])}）。排除全 WAIT 行后，切换标签占 {percent(d['change_pct_without_all_wait'])}。",
        f"- 含切换的 DIRECT 共 {d['change_turns']:,} 轮（{percent(d['direct_with_change_pct'])}），其中多次切换 {d['multi_change_turns']:,} 轮。",
        f"- 紧跟 DIRECT 的切换标签 {d['prefix_changes']:,} 个（占全部 DIRECT 的 {percent(d['direct_prefix_change_pct'])}），正文中间另有 {d['internal_changes']:,} 个。",
        "",
        "## 仅调整 SPK_CHANGE，其他三类固定为 1",
        "",
        "| 权重 | SPK_CHANGE 权重占比 | 总权重增幅 |",
        "|---:|---:|---:|",
    ]
    for scenario in s["weight_scenarios"]:
        lines.append(
            f"| {scenario['weight']}× | {percent(scenario['change_pct'])} | {percent(scenario['total_increase_pct'])} |"
        )
    lines += [
        "",
        "统计覆盖原始 JSONL 全部行，未模拟训练时的长度处理和打包。权重占比仅按 Token 数加权，无法直接反映实际 loss 或梯度贡献。",
        "切换标签覆盖说话人和语种切换。建议先比较 1× 和 3×，同时检查漏报、误报、切换后首词漏识别和整体 CER/WER。",
    ]
    if "over_limit" in s["cache"]:
        lines.append(
            f"缓存记录超过 {s['cache']['length_limit']:,} Token 的有 {s['cache']['over_limit']:,} 行，本统计包含这些行。"
        )
    return "\n".join(lines) + "\n"


def write_result(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    Path(f.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, default=TRAIN, help="默认 final_with_hints/train.jsonl"
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="本地 HF 模型目录，默认从同名 .cache/fourth_cache.json 读取",
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, help="报告目录，默认 v2/token_stats")
    args = parser.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    if hasattr(os, "nice"):
        os.nice(15)
    train = args.train.resolve(strict=True)
    out = (
        args.output_dir
        or (
            ROOT / "token_stats"
            if train == TRAIN.resolve()
            else train.with_suffix(".token_stats")
        )
    ).resolve()
    before = train.stat()
    model, info = resolve_model(train, args.model, before)
    if (
        out == train.parent
        or out.is_relative_to(train.with_suffix(".cache").resolve())
        or out.is_relative_to(model)
    ):
        raise ValueError("请使用独立报告目录，避免写入训练集、缓存或模型目录")
    print(
        f"[CPU] {args.workers} 进程，输入 {train}，分词器 {model / 'tokenizer.json'}",
        flush=True,
    )
    counts = count_file(train, model, args.workers)
    after = train.stat()
    if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("统计期间 train.jsonl 发生变化，未发布报告")
    summary = summarize(counts, train, model, info)
    md = report(summary)
    out.mkdir(parents=True, exist_ok=True)
    write_result(
        out / "summary.json", orjson.dumps(summary, option=orjson.OPT_INDENT_2)
    )
    write_result(out / "report.md", md.encode("utf-8"))
    print(md)
    print(f"[完成] {out / 'report.md'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        sys.exit(f"[错误] {exc}")
