#!/usr/bin/env python3
"""一次构建全量 1 秒 SFT。依次写入主集、单人术语、旧去人声 WAV。

python3 -u Data-Scripts/build_full_sft.py timestamped.background.jsonl terms.jsonl \
    datasets/sft90_gspo10_1128/residual_20000 --output-dir datasets/1221/sft_full

只引用已有音频。保留原声和残差两种样本，不读取旧 train，不抽样、替换或划分 GSPO。
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import soundfile as sf

import recast_1s
import recast_terms_1s


def residual_paths(source):
    """旧任务目录按 manifest 顺序读取。直接提供音频目录时递归读取全部 WAV。"""
    if source.is_dir() and (source / "manifest.jsonl").is_file():
        source = source / "manifest.jsonl"
    if source.is_dir():
        root = source / "audio" if (source / "audio").is_dir() else source
        paths = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".wav" and p.is_file())
    else:
        paths = []
        with source.open(encoding="utf-8-sig") as stream:
            for line, raw in enumerate(stream, 1):
                try:
                    item = json.loads(raw)
                    # 旧 train_line 和 source 可能已失效。只定位实际残差音频。
                    saved = item.get("residual_audio")
                    filename = item.get("file") or (Path(saved).name if saved else None)
                    if not filename or Path(filename).name != filename or Path(filename).suffix.lower() != ".wav":
                        raise ValueError("需要 file 或 residual_audio 指向去人声 WAV")
                    path = source.parent / "audio" / filename
                    if not path.is_file() and saved:
                        path = source.parent / saved
                    if not path.is_file() or path.suffix.lower() != ".wav":
                        raise ValueError(f"缺少残差 WAV {path}")
                    paths.append(path)
                except (ValueError, AttributeError, TypeError) as exc:
                    raise ValueError(f"{source} 第 {line} 行，{exc}") from exc
    if not paths:
        raise ValueError(f"未找到去人声 WAV，请检查 {source}")
    return paths


def residual_header(path):
    """先检查旧 WAV，避免处理几百万条主集后才发现残差文件不可用。"""
    try:
        info = sf.info(str(path))
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"无法读取残差 {path}，{exc}") from exc
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"残差音频无效 {path}")
    return recast_1s.json_line(dict(wav=str(path), frames=info.frames, rate=info.samplerate))


def residual_record(record, root, args, *, sidecar):
    row = recast_1s.build_sft_row([], Path(record["wav"]), record["frames"], record["rate"], 1000, args.number_format,
                                  protocol=recast_1s.POLICY, silence_only=True)
    n = len(row["audios"])
    sidecar.update(timestamp_line=None, languages=[], turn_languages=[None] * n)
    return row, Counter(audio_turns=n, wait_audio_turns=n, direct_audio_turns=0), None


def process_residual(raw, root, args):
    return recast_1s.process_line(raw, root, args, convert=residual_record)


def check_input(path, fields):
    with path.open("rb") as stream:
        raw = stream.readline()
    if not raw:
        raise ValueError(f"空文件 {path}")
    try:
        row = json.loads(raw)
    except ValueError:
        return  # 交给逐行重铸，保留坏行号和错误信息。
    if isinstance(row, dict) and fields.isdisjoint(row):
        raise ValueError(f"{path} 输入格式不符，请核对文件及顺序")


def build(args, *, main_rows=iter, main_processor=recast_1s.process_line):
    base, terms, residual = (p.resolve(strict=True) for p in (args.timestamps, args.terms, args.residual))
    check_input(base, {"audios", "messages", "output"})
    check_input(terms, {"audio", "术语", "句子"})
    out = args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f"输出目录已存在，请指定新目录 {out}")
    print(f"[预检] 检查旧去人声 WAV {residual}", flush=True)
    paths = residual_paths(residual)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        headers = list(pool.map(residual_header, paths))
    out.mkdir(parents=True, exist_ok=False)
    print(f"[开始] 主集全量 + 单人术语全量 + 旧去人声 {len(paths):,} 条，{args.workers} 进程", flush=True)
    report = dict(chunk_ms=1000, system_prompt="FOCUSED_SPEAKER_DIGITS", kept=0, rejected=0, sources={},
                  tail_policy=args.tail_policy, continuation_gap_ms=args.continuation_gap_ms,
                  main_short_wait=recast_1s.short_wait_settings(args))
    train, turns = out / "train.jsonl", out / "turns.jsonl"
    pending = out / "train.jsonl.partial"
    with pending.open("xb") as dst, turns.open("xb") as index, \
            (out / "rejected.jsonl").open("x", encoding="utf-8") as errors:

        def append(kind, path, src, processor):
            print(f"[{kind}] {path}", flush=True)
            kept, bad, stats, gap = recast_1s.append_records(
                src, path.parent, args, dst, index, errors, processor=processor, source=kind)
            report["sources"][kind] = dict(input=str(path), rows=kept+bad, kept=kept, rejected=bad,
                                           stats=stats, longest_unannotated_gap=gap)
            report["kept"] += kept
            report["rejected"] += bad
            print(f"[{kind}] 写入 {kept:,} 条，异常 {bad:,} 条", flush=True)
            if kind != "residual":
                print(f"[{kind}] 截至最后标注 {stats['open_ended_rows']:,} 条，"
                      f"去末尾句号 {stats['terminal_periods_removed']:,} 处，"
                      f"去句中句号 {stats['internal_periods_removed']:,} 处，"
                      f"句号改逗号 {stats['internal_periods_to_comma']:,} 处", flush=True)
            if not kept or (kind == "residual" and kept != len(paths)):
                raise ValueError(f"{kind} 未生成有效数据或残差未全部写入，详见 {errors.name}")

        with base.open("rb") as stream:
            append("main", base, main_rows(stream), main_processor)
        with terms.open("rb") as stream:
            append("terms", terms, stream, recast_terms_1s.process)
        append("residual", residual, iter(headers), process_residual)

    for file in (out / "token.txt", out / "train.jsonl.tokens.txt"):
        file.write_bytes(("\n".join(recast_1s.POLICY.tokens) + "\n").encode())
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.rename(train)
    print(f"[完成] {train}，共 {report['kept']:,} 条，异常 {report['rejected']:,} 条", flush=True)
    if report["rejected"]:
        print(f"[注意] 请核对未能重铸的标注 {out / 'rejected.jsonl'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("timestamps", type=Path, help="全量主集时间戳 JSONL")
    parser.add_argument("terms", type=Path, help="单人术语时间戳 JSONL")
    parser.add_argument("residual", type=Path, help="旧 residual_20000 目录、manifest.jsonl 或残差 WAV 目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="新建的输出目录")
    parser.add_argument("--workers", type=int, default=32)
    parser.set_defaults(number_format="normalized", legacy=False, focused_prompt=True, language="zh")
    args = recast_1s.parse_recast_args(parser, argv)
    if args.workers < 1 or (sys.platform == "win32" and args.workers > 61):
        parser.error("--workers 必须为正数，Windows 上最多 61")
    try:
        build(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
