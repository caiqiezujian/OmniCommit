#!/usr/bin/env python3
"""从已完成背景音合并的主集生成 1 秒 SFT。plan → infer → decide → build，最后按需运行 cache。"""
import argparse
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path
import subprocess
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from artifacts import existing_plan, identity, joined_rows, load, plan, save
from decisions import decide
from review import infer
from switch_rules import FOURTH, process_main
import build_full_sft
import recast_1s

# 默认数据目录相对脚本所在的 Fourth/ 定位。命令行相对路径从当前工作目录解析。
ROOT = FOURTH / "datasets" / "1221"
TIMESTAMPS = ROOT / "timestamped.background.jsonl"
TERMS = Path("/data/data_process/yb/multilingual_asr/data/TTS-terms-2/timestamped.jsonl")
RESIDUAL = FOURTH / "datasets/sft90_gspo10_1128/residual_20000/audio"
WORK = ROOT / "punctuation_review"
OUTPUT = ROOT / "sft_full_v3"
QWEN = Path("/data/yb/models/Qwen3.8-27B")
ASR_MODEL = Path("/data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct")
GPU_GROUPS = ["0,1", "2,3", "4,5", "6,7"]


@contextmanager
def locked(work):
    work.mkdir(parents=True, exist_ok=True)
    with (work / "run.lock").open("a") as f:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"其他任务正在使用 {work}") from None
        yield


def build(args, manifest):
    summary = load(args.work_dir / "summary.json")
    if (manifest["settings"]["source"] != identity(args.timestamps)
            or summary["plan"] != manifest["signature"]
            or summary["inference"] != load(args.work_dir / "inference.json")["signature"]):
        raise ValueError("主集、筛选计划或审查结果不匹配，禁止错位修改")
    print(f"[构建] 使用 {args.work_dir / 'decisions.jsonl'}，"
          f"删除比例 {summary['delete_percent']}%，种子 {summary['seed']}", flush=True)
    rows = partial(joined_rows, work=args.work_dir, manifest=manifest, summary=summary)
    build_full_sft.build(args, main_rows=rows, main_processor=process_main)
    stats = load(args.output_dir / "summary.json")["sources"]["main"]["stats"]
    save(args.output_dir / "punctuation_summary.json", summary)
    print(f"[有效主集] 换语种句号改停顿 {stats.get('switch_periods_to_comma', 0):,} 处，"
          f"删除 {stats.get('switch_periods_removed', 0):,} 处", flush=True)


def cache(args):
    train = args.output_dir / "train.jsonl"
    if not train.is_file():
        raise ValueError(f"缺少 {train}，请先完成 build")
    subprocess.run([sys.executable, "-u", str(FOURTH / "SFT-Scripts/prepare_packing_cache.py"),
                    str(train), "--model", str(args.asr_model), "--output", str(args.output_dir / "train.cache"),
                    "--workers", str(args.workers), "--max-length", "4096", "--shuffle-seed", "42"], check=True)


def run(args):
    if args.stage == "cache":
        cache(args)
        return
    with locked(args.work_dir):
        manifest = plan(args) if args.stage in ("plan", "all") else existing_plan(args.work_dir)
        if args.stage in ("infer", "all"):
            infer(args, manifest)
        if args.stage in ("decide", "all"):
            decide(args, manifest)
        if args.stage in ("build", "all"):
            build(args, manifest)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("stage", choices=("plan", "infer", "decide", "build", "all", "cache"),
                        help="all 运行到 train.jsonl，cache 需另在训练环境执行")
    parser.add_argument("--timestamps", type=Path, default=TIMESTAMPS, help="混音完成后的全量主集")
    parser.add_argument("--work-dir", type=Path, default=WORK, help="计划、批次与标点决策目录")
    parser.add_argument("--terms", type=Path, default=TERMS, help="单人术语时间戳")
    parser.add_argument("--residual", type=Path, default=RESIDUAL, help="去人声 WAV 目录或 manifest")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="新建的 SFT 目录")
    parser.add_argument("--model", type=Path, default=QWEN, help="infer 使用的本地 Qwen 文本模型")
    parser.add_argument("--gpu-groups", nargs="+", default=GPU_GROUPS, help="推理卡组，组内卡号用逗号分开")
    parser.add_argument("--workers", type=int, default=32, help="CPU 并发数")
    parser.add_argument("--batch-size", type=int, default=2048, help="plan 时固定的每批候选数")
    parser.add_argument("--delete-percent", type=int, default=5, help="decide 对不完整句号的删除百分比")
    parser.add_argument("--seed", type=int, default=42, help="decide 选取删除位置的种子")
    parser.add_argument("--asr-model", type=Path, default=ASR_MODEL, help="cache 使用的 Hugging Face ASR 基座")
    parser.set_defaults(number_format="normalized", legacy=False, focused_prompt=True, language="zh")
    args = recast_1s.parse_recast_args(parser, argv)
    if args.workers < 1 or args.batch_size < 1 or not 0 <= args.delete_percent <= 100:
        parser.error("并发数和批大小必须为正数，删除百分比应为 0 到 100")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[错误] {exc}")
