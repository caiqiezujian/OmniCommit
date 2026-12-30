#!/usr/bin/env python3
"""Fourth 全量 train 构建。all 执行至混合分块和音频预检，cache 在训练环境单独执行。"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
FOURTH = HERE.parent
sys.path[:0] = [str(HERE), str(FOURTH), str(FOURTH / "Data-Scripts")]

import append_silence
import backfill
import checkpoints as cp
import entity_index
import finish
import stages

from bc_realign.resegment import exclusive

DATA = FOURTH / "datasets"
SILENCE = DATA / "sft90_gspo10_1128/train.silence.1000ms.jsonl"
DEFAULTS = {
    "timestamps": DATA / "1230/timestamp_punctuated/timestamped.jsonl",
    "tts1": DATA / "1221/TTS.timestamps.jsonl",
    "tts2": DATA / "1224/merged.timestamps_v2.jsonl",
    "residual": DATA / "sft90_gspo10_1128/residual_20000/audio",
    "old_train": DATA / "1224/sft_entity/train.jsonl",
}
STEPS = ("prepare", "index", "build", "clean", "entities", "mix")


def collect(root, parts, stage, name, target):
    dest = root / target
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        for part in parts:
            with (root / stage / part["id"] / name).open("rb") as src:
                shutil.copyfileobj(src, stream)
    tmp.replace(dest)


def reconcile(root, parts):
    """Do not double count old hints if a path occurs multiple times on either side."""
    hits = Counter()
    for part in parts:
        with (root / "clean" / part["id"] / "hits.jsonl").open("rb") as stream:
            hits.update(map(int, stream))
    duplicates = [key for key, n in hits.items() if n > 1]
    counts = Counter()
    db = root / "index" / entity_index.DB_NAME
    tmp = cp.stage_root(root, "entities") / "missing.partial"
    with (
        closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as con,
        tmp.open("wb") as log,
    ):
        for old_line, path, n, repeated in con.execute(
            "SELECT line,path,n,hints IS NULL FROM old"
        ):
            if repeated:
                reason = "duplicate_old"
            elif not hits[old_line]:
                reason = "missing_audio"
            elif hits[old_line] > 1:
                reason = "duplicate_new"
            else:
                continue
            counts["status_" + reason] += n
            log.write(
                stages.line(
                    {"old_line": old_line, "path": path, "hints": n, "status": reason}
                )
            )
    tmp.replace(tmp.with_name("unmatched_paths.jsonl"))
    cp.save(root / "clean/duplicates.json", duplicates)
    return counts


def report(root, report):
    b, c, e = report["build"], report["clean"], report["entities"]
    old = report["index"]["old_hint_turns"]
    outcomes = {k[7:]: n for k, n in e.items() if k.startswith("status_")}
    if sum(outcomes.values()) != old or e["migrated_turns"] != sum(
        e["status_" + k] for k in stages.SUCCESS
    ):
        raise ValueError("干预词迁移总数与旧集不符")
    aux = report["sources"]
    text = [
        "# Fourth 训练数据构建",
        "",
        f"主集保留 {b['main']:,} 行，其中去尾 {b['trim_tail']:,} 行，已含 1230/new_data {b['paired']:,} 行。主集拒收 {b['rejected']:,} 行。",
        f"第一批独有 {aux['first_only_terms']:,} 个术语，保留 {b['tts1']:,} 行。第二批保留 {b['tts2']:,} 行。全 WAIT 残差 {b['residual']:,} 行。",
        f"第二批覆盖 {aux['shared_terms']:,} 个共同术语，替换第一批 {aux['tts1_replaced']:,} 行。两批分别排除尖括号正文 {aux['tts1_filtered']:,} 和 {aux['tts2_filtered']:,} 行。",
        f"主集清理 {c['changed_turns']:,} 轮口水词，其中 {c['to_wait']:,} 轮改为 WAIT。",
        "",
        "## 旧词表迁移",
        "",
        f"旧集 {old:,} 组，至少迁移一部分 {e['migrated_turns']:,} 组（{e['migrated_turns'] / old:.2%}），其中部分成功 {e['status_partial']:,} 组。未迁移 {old - e['migrated_turns']:,} 组。",
        f"拆到多轮 {e['split_groups']:,} 组。唯一匹配录音内，原提示轮命中正文 {e['occurrences']:,} 处，新正文定位成功 {e['matched_occurrences']:,} 处。其中跨轮词 {e['cross_turn_occurrences']:,} 处，首次输出距旧提示超过 2 秒 {e['over_two_seconds']:,} 处。",
        "每个提示轮按一组统计。纯干扰提示不计入正文命中，同一位置的嵌套词随最长词计一次。partial 组可能同时属于多轮拆分。",
        f"混合分块前 {e['output_hint_rows']:,} 条录音的 {e['output_hint_turns']:,} 轮带词表。多个旧词表可合并到同一轮。未匹配提示不影响对应新录音的保留。",
        "",
        "| 迁移结果 | 旧提示组数 |",
        "|---|---:|",
        *(
            f"| {key} | {value:,} |"
            for key, value in sorted(outcomes.items(), key=lambda x: -x[1])
        ),
    ]
    text.extend(["", "| 逐词定位结果 | 出现次数 |", "|---|---:|"])
    text.extend(
        f"| {key[5:]} | {value:,} |"
        for key, value in sorted(e.items())
        if key.startswith("term_")
    )
    if "final" in report:
        final = report["final"]
        f = final["counts"]
        q = final["mix"]["quotas"]
        text.extend(
            [
                "",
                "## 最终训练文件",
                "",
                f"共 {f['rows']:,} 行。按总行数 2% 抽样，目标 {final['mix']['target']:,} 行，实际混合 {final['mix']['selected']:,} 行。",
                f"全 WAIT {q['all_wait']:,} 行、普通 {q['plain']:,} 行、热词 {q['entity']:,} 行。混合后 {f.get('entity_rows', 0):,} 条录音的 {f.get('entity_turns', 0):,} 轮带热词。",
                "已核查训练格式、统一指令、热词格式、音频文件头和切片范围。未逐段解码或复听。",
            ]
        )
    cp.save(root / "summary.json", report)
    tmp = root / "report.md.partial"
    tmp.write_text("\n".join(text) + "\n", encoding="utf-8")
    tmp.replace(root / "report.md")


def run(args):
    root = args.root
    if args.stage == "append-silence":
        append_silence.append(root, args.silence or SILENCE, args.workers)
        return
    if args.stage == "backfill":
        backfill.run(root, args.input, args.workers)
        return
    if args.stage == "cache":
        cache(args)
        return
    recipe = cp.config(args, DEFAULTS)
    parts = cp.prepare(root, recipe, args.workers)
    if args.stage == "prepare":
        return
    stats = {"sources": cp.read(root / "prepare/plan.json")["sources"]}
    out = cp.stage_root(root, "entities")
    out.mkdir(exist_ok=True)
    db = root / "index" / entity_index.DB_NAME
    info = db.with_name("summary_v2.json")
    if info.exists():
        saved = cp.read(info)
        cp.require_files(db.parent, {db.name: saved["identity"]})
        stats["index"] = saved["counts"]
    else:
        if args.stage not in ("index", "all"):
            raise ValueError("请先执行 index")
        stats["index"] = entity_index.build_index(
            Path(recipe["paths"]["old_train"]), db.parent, args.workers
        )
        cp.save(info, {"counts": stats["index"], "identity": cp.identity(db)})
    if args.stage == "index":
        print(f"[index] {stats['index']}")
        return
    for name in ("build", "clean", "entities"):
        perform = args.stage in (name, "all")
        counts = cp.stage(root, name, parts, args.workers, run=perform)
        stats[name] = counts
        cp.verify_inputs(recipe)
        if name == "clean":
            if perform or not (out / "unmatched.json").is_file():
                missing = reconcile(root, parts)
                cp.save(out / "unmatched.json", missing)
            else:
                missing = cp.read(out / "unmatched.json")
        if name == "entities":
            counts.update(missing)
            if not (out / "final").exists():
                report(out, stats)
            print(
                f"[热词] 迁移 {counts['migrated_turns']:,}/{stats['index']['old_hint_turns']:,} 组，"
                f"拆到多轮 {counts['split_groups']:,} 组，部分成功 {counts['status_partial']:,} 组，报告 {out / 'report.md'}",
                flush=True,
            )
        if perform:
            src, dest = {
                "build": ("rejected.jsonl", "rejected.jsonl"),
                "clean": ("edits.jsonl", "filler_edits.jsonl"),
                "entities": ("migration.jsonl", "migration.jsonl"),
            }[name]
            target = cp.stage_root(root, name)
            if not (target / dest).exists():
                collect(target, parts, name, src, dest)
            cp.save(target / name / "summary.json", counts)
            print(f"[{name} 完成] {dict(counts)}", flush=True)
        if name == args.stage:
            return
    stats["final"] = finish.publish(
        root, parts, recipe, args.workers, stats["entities"]
    )
    report(out, stats)
    print(
        f"[完成] {stats['final']['counts']['rows']:,} 行，{out / 'final/train.jsonl'}，报告 {out / 'report.md'}"
    )


def cache(args):
    parent = cp.stage_root(args.root, "entities")
    folder = parent / (append_silence.OUTPUT if args.with_silence else "final")
    if args.with_hints:
        folder = parent / backfill.OUTPUT
    elif (parent / backfill.OUTPUT).exists():
        print(
            "[提示] 本次缓存不含第三批回填。使用回填版请运行 cache --with-hints。",
            flush=True,
        )
    elif not args.with_silence and (parent / append_silence.OUTPUT).exists():
        print(
            "[提示] 本次缓存原始 final，不包含追加的静音。缓存追加版请使用 cache --with-silence。",
            flush=True,
        )
    train = folder / "train.jsonl"
    out = folder / "train.cache"
    report = cp.read(folder / "summary.json")
    cp.require_files(folder, report["files"])
    model = args.model.resolve(strict=True)
    if not out.exists():
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(FOURTH / "SFT-Scripts/prepare_packing_cache.py"),
                str(train),
                "--model",
                str(model),
                "--output",
                str(out),
                "--workers",
                str(args.workers),
                "--max-length",
                "4096",
                "--shuffle-seed",
                "42",
            ],
            check=True,
        )
    info = cp.read(out / "fourth_cache.json")
    for filename in ("tokens.txt", "check.jsonl", "state.json", "dataset_info.json"):
        if not (out / filename).is_file():
            raise ValueError(f"缓存缺少 {filename}，请检查 {out}")
    if (
        info["source"] != str(train)
        or [info["source_size"], info["source_mtime_ns"]] != cp.identity(train)
        or info["hf_model"] != str(model)
        or info["rows"] != report["counts"]["rows"]
        or (report["counts"].get("entity_rows") and not info["entity_probe_verified"])
    ):
        raise ValueError("训练缓存与最终文件或基座不符，或缺少热词抽验")
    print(
        f"[cache] {info['rows']:,} 行，超过 4096 token {info['over_limit']:,} 行，{out}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "stage", choices=(*STEPS, "all", "append-silence", "backfill", "cache")
    )
    parser.add_argument(
        "--input", type=Path, help="backfill 使用的第三批加好干预词的 train.jsonl"
    )
    parser.add_argument(
        "--silence",
        type=Path,
        help=f"append-silence 使用的全 WAIT 清单，默认为 {SILENCE}",
    )
    cache_source = parser.add_mutually_exclusive_group()
    cache_source.add_argument(
        "--with-silence", action="store_true", help="cache 使用已追加静音的训练集"
    )
    cache_source.add_argument(
        "--with-hints",
        action="store_true",
        help="cache 使用追加静音并回填第三批热词的训练集",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DATA / "1230/train_pipeline",
        help="本轮独立输出目录",
    )
    for name, default in DEFAULTS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=Path,
            help=f"首次运行使用 {default}，后续沿用本轮配置",
            default=argparse.SUPPRESS,
        )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shard-rows", type=int, help="默认每片 2048 条")
    parser.add_argument("--seed", type=int, help="混合抽样种子，默认 42")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct"),
    )
    args = parser.parse_args(argv)
    if (args.stage == "backfill") != (args.input is not None):
        parser.error("仅 backfill 必须提供 --input 第三批加好干预词的 train.jsonl")
    if args.silence and args.stage != "append-silence":
        parser.error("--silence 仅用于 append-silence")
    if (args.with_silence or args.with_hints) and args.stage != "cache":
        parser.error("--with-silence 和 --with-hints 仅用于 cache")
    if not 1 <= args.workers <= 32 or (
        args.shard_rows is not None and args.shard_rows < 1
    ):
        parser.error("进程数应在 1–32 之间，分片行数必须为正")
    try:
        args.root = args.root.expanduser().resolve()
        args.root.mkdir(parents=True, exist_ok=True)
        with exclusive(args.root):
            run(args)
    except (
        ValueError,
        OSError,
        RuntimeError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"[错误] {exc}\n")


if __name__ == "__main__":
    main()
