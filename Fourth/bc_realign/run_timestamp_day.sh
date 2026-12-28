#!/usr/bin/env bash
# 在 4 卡与 8 卡的答案合并完成后运行。所有相对路径均以 Fourth 为基准。
# bash bc_realign/run_timestamp_day.sh [--python /path/to/python] [--help]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${PYTHON:-/data/yb/vens/bc_align/bin/python}
if [[ ${1:-} == --python ]]; then
    python_bin=${2:?--python 需要解释器路径}
    shift 2
elif [[ -z ${PYTHON:-} && ! -x $python_bin ]]; then
    python_bin=python3
fi
exec "$python_bin" -u -c 'import sys; exec(sys.stdin.read())' "$@" <<'PY'
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path.cwd()))
from bc_realign import resegment as rs
from bc_realign.batching import BatchLimits, DEFAULT_BUDGET
from bc_realign.run import dump, fingerprint, load, pin, positive, sha


def options():
    p = argparse.ArgumentParser(
        prog="bash bc_realign/run_timestamp_day.sh",
        description="合并切分答案后，全量恢复切点、重标、核验并筛选。"
                    "参数优先于同名大写环境变量，连字符换成下划线。"
                    "可用 PYTHON 或将 --python 放在首位指定解释器。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name in ("data-dir", "abc", "prepared", "merged", "resegment-work", "segmented-dir",
                 "align-work", "realigned", "screened"):
        p.add_argument("--" + name, type=Path, default=os.getenv(name.upper().replace("-", "_")),
                       help="相对 Fourth 或绝对路径")
    for name, default in (("asr-model", "/data/yb/models/Qwen3-ASR-1.7B"),
                          ("align-model", "/data/yb/models/Qwen3-ForcedAligner-0.6B"),
                          ("ctc-model", "/data/yb/models/mms-300m-1130-forced-aligner"),
                          ("gpus", "0,1,2,3,4,5,6,7"), ("workers", "32"), ("shards", "256"),
                          ("batch-buffer", "2"), ("prefetch-workers", "4"),
                          ("max-span-ms", "2000")):
        key = name.upper().replace("-", "_")
        p.add_argument("--" + name, default=os.getenv(key, default), help=key)
    p.add_argument("--batch-size", type=positive, default=os.getenv("BATCH_SIZE"),
                   help="兼容旧命令，为未单独指定的 ASR 和对齐批次设置共同上限")
    p.add_argument("--asr-batch-size", type=positive, default=os.getenv("ASR_BATCH_SIZE"),
                   help="每卡每批 ASR 条数上限，未指定共同上限时取 64")
    p.add_argument("--align-batch-size", type=positive, default=os.getenv("ALIGN_BATCH_SIZE"),
                   help="每卡每批对齐条数上限，未指定共同上限时取 128")
    p.add_argument("--audio-budget-seconds", type=positive, default=os.getenv("AUDIO_BUDGET_SECONDS", DEFAULT_BUDGET),
                   help="每卡每批按最长音频补齐后的总秒数上限")
    p.add_argument("--multilingual-global", choices=["reference", "skip"],
                   default=os.getenv("MULTILINGUAL_GLOBAL", "reference"), help="多语整段 ASR")
    p.add_argument("--include-a", action=argparse.BooleanOptionalAction,
                   default=os.getenv("INCLUDE_A", "0") == "1", help="将结构合格 A 一并写入主集")
    a = p.parse_args()
    a.limits = BatchLimits.from_args(a)
    base = a.data_dir or Path("datasets/1224")
    a.abc = a.abc or base / "timestamp_abc"
    a.prepared = a.prepared or base / "timestamp_bc_clean"
    a.merged = a.merged or base / "bc_partition_text_v2/merged.jsonl"
    if not a.resegment_work:
        v3 = base / "bc_resegment_work_v3"
        a.resegment_work = v3 if (v3 / "manifest.json").is_file() else base / "bc_resegment_work_v2"
    a.segmented_dir = a.segmented_dir or base / "bc_resegmented_v3"
    a.align_work = a.align_work or base / "bc_align_work_v4"
    a.realigned = a.realigned or base / "bc_realigned_v4"
    a.screened = a.screened or base / "bc_screened_v4"
    return a


def run(*args):
    command = [sys.executable, "-u", *map(str, args)]
    print("$", shlex.join(command))
    subprocess.run(command, stdin=subprocess.DEVNULL, check=True)


def check(condition, where):
    if not condition:
        raise ValueError(f"{where} 不完整或来源、参数不符，请核对目录或指定新输出目录")


def outputs(folder, *files):
    return [sha((folder / "summary.json").read_bytes()),
            *[fingerprint(folder / name) for name in files]]


def restore(a, workers):
    src, dst = a.resegment_work, a.segmented_dir
    info, prep = rs.manifest(src), load(a.prepared / "summary.json")
    check(info["partial"] is False and info["rows"] == sum(prep["counts"].get(g, 0) for g in "BC"), src)
    # 每个答案首行包含对应输入、配置及整片结果的摘要。复跑不重复扫描数十 GB 原文。
    def source():
        headers = []
        for part in info["parts"]:
            with (src / "answers" / part["name"]).open("rb") as f:
                headers.append(f.readline())
        return [str(src.resolve()), fingerprint(a.merged), sha(dump(info)),
                sha((src / "inference.json").read_bytes()), sha(b"".join(headers))]

    signature = source()
    segmented = dst / "segmented.jsonl"
    receipt = dst / ".timestamp_day.json"
    if not dst.exists():
        run("bc_realign/resegment.py", "finish", a.merged, src, dst, *workers)
    elif receipt.exists():
        print("[断点] 已有语义切分，核对分片摘要")
    else:
        # 手动 finish 的旧汇总没有分片摘要。只在首次接管时逐行验证，绝不重新推理。
        print("[核对] 首次复用手动恢复的切分，逐行检查原文、分片和切点")
        with rs.exclusive(src), segmented.open("rb") as f:
            tasks = rs.chunks(rs.finish_items(a.merged, src, info))
            count = 0
            for records, *_ in rs.abc.audit.parallel(rs.finish_batch, tasks, int(a.workers)):
                for _, raw in records:
                    check(f.readline() == raw, segmented)
                count += len(records)
                if count % 50000 < len(records):
                    print(f"[核对] 已处理 {count:,}/{info['rows']:,} 条")
            check(not f.readline(), segmented)
    summary = load(dst / "summary.json")
    check(summary["partial"] is False and summary["ok"] + summary["failed"] == summary["rows"]
          == info["rows"] and signature == source(), dst)
    pin(receipt, dict(source=signature, outputs=outputs(dst, "segmented.jsonl", "failed.jsonl")))
    return segmented


def main(a):
    workers = ["--workers", a.workers]
    print(f"[1/4] 恢复语义切分 {a.resegment_work} → {a.segmented_dir}")
    segmented = restore(a, workers)
    print(f"[2/4] 逐片续跑 {a.align_work}，GPU {a.gpus}，每卡 ASR 上限 {a.limits.asr}，"
          f"对齐上限 {a.limits.align}，每批补齐预算 {a.limits.seconds} 秒，多语整段 {a.multilingual_global}")
    # 每次都由 align 核对原始清单、模型、策略和分片计划，齐全时不会启动模型。
    run("bc_realign/run.py", "align", a.prepared, a.align_work, "--segmented", segmented,
        "--asr-model", a.asr_model, "--align-model", a.align_model, "--ctc-model", a.ctc_model,
        "--gpus", a.gpus, "--shards", a.shards,
        "--asr-batch-size", a.limits.asr, "--align-batch-size", a.limits.align,
        "--audio-budget-seconds", a.limits.seconds,
        "--batch-buffer", a.batch_buffer, "--prefetch-workers", a.prefetch_workers,
        "--multilingual-global", a.multilingual_global, *workers)
    plan = a.align_work / "plan.json"
    print(f"[3/4] 核验重标 {a.realigned}")
    if not a.realigned.exists():
        run("bc_realign/run.py", "finish", a.align_work, a.realigned, *workers)
    else:
        print("[断点] 已有重标结果，核对对齐计划")
    r = load(a.realigned / "summary.json")
    check(r["partial"] is False and r.get("plan_sha256") == sha(plan.read_bytes())
          and r["audio_map_sha256"] == load(a.prepared / "summary.json")["audio_map_sha256"]
          and r["segment"] == dict(mode="precut", segmented=str(segmented.resolve())), a.realigned)
    aligned = outputs(a.realigned, "status.jsonl", "word_timestamps.jsonl", "B.jsonl", "C.jsonl")
    pin(a.realigned / ".timestamp_day.json", aligned)
    print(f"[4/4] 筛选并恢复混音路径 {a.screened}")
    if not a.screened.exists():
        run("bc_realign/screen_sft.py", a.abc, a.prepared, a.realigned, a.screened, *workers,
            "--max-span-ms", a.max_span_ms, *(["--include-a"] if a.include_a else []))
    else:
        print("[断点] 已有筛选结果，核对来源和参数")
    s = load(a.screened / "summary.json")
    check(s["status_sha256"] == r["status_sha256"] and s["audio_map_sha256"] == r["audio_map_sha256"]
          and s["include_a"] == a.include_a and s["max_span_ms"] == int(a.max_span_ms), a.screened)
    pin(a.screened / ".timestamp_day.json", dict(
        realigned=aligned, abc=[fingerprint(a.abc / name) for name in ("A.jsonl", "index.tsv")],
        outputs=outputs(a.screened, "timestamped.jsonl", "pending.jsonl", "review.jsonl",
                        "review_reasons.jsonl", "structural_only.jsonl", "report.md")))
    print(f"[完成] 主集 {s['timestamped_rows']:,} 行，{a.screened / 'timestamped.jsonl'}")


try:
    main(options())
except subprocess.CalledProcessError as exc:
    sys.exit(exc.returncode)
except (ValueError, KeyError, OSError, RuntimeError) as exc:
    sys.exit(f"[错误] {exc}")
PY
