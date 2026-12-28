#!/usr/bin/env python3
"""B/C 双机交接。八卡依次执行 split、first、finish，四卡只运行剩余包。详见 parallel.md。"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from bc_realign import handoff, phrase_timing, quality, resegment as pipe, run, waves
from bc_realign.run import dump, fingerprint, load, pin, sha


def options(argv, *, native=False, switch=False):
    native = native or switch
    parser = argparse.ArgumentParser(description="复用 27B 短语，原生时间戳对齐，不加载 ASR。" if native else __doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    folder = "bc_parallel_native" if native else "bc_parallel"
    if switch:
        folder = "bc_parallel_switch"
    for name, label in (("split", "合并两机断点，打包未完成行"), ("first", "仅重标已完成的切分"),
                        ("finish", "接收补跑结果，补标、核验并恢复混音")):
        if native and name == "split":
            continue
        cmd = subs.add_parser(name, help=label, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        cmd.add_argument("--data-dir", type=Path, default=FOURTH / "datasets/1224", help="数据根目录")
        cmd.add_argument("--root", type=Path, help=f"独立工作目录，默认数据根目录下 {folder}")
        cmd.add_argument("--workers", type=run.positive, default=32, help="CPU 进程数")
        if name == "split":
            cmd.add_argument("--work", type=Path, help="八卡旧工作目录，自动找 v3，回退 v2")
            cmd.add_argument("--snapshot", type=Path, help="四卡旧 pack，默认 bc_4gpu_snapshot")
            continue
        cmd.add_argument("--prepared", type=Path, help="B/C 干声目录，默认 timestamp_bc_clean")
        cmd.add_argument("--reuse-from", type=Path, help="只读复用旧任务 snapshot 和 first/phrases，输出到独立 --root")
        if native:
            cmd.set_defaults(alignment_policy=phrase_timing.SWITCH if switch else phrase_timing.NATIVE,
                             asr_model=None, similarity=None,
                             multilingual_global="off")
        else:
            cmd.add_argument("--alignment-policy", choices=(phrase_timing.POLICY, phrase_timing.BOUNDED),
                             default=phrase_timing.POLICY, help="V3 按短语分语种编码，优先整条对齐，局部重试限制扩窗")
            cmd.add_argument("--asr-model", type=Path, default=Path("/data/yb/models/Qwen3-ASR-1.7B"))
            cmd.add_argument("--asr-batch-size", type=run.positive, default=64)
            cmd.add_argument("--similarity", type=float, default=.80)
            cmd.add_argument("--multilingual-global", choices=("reference", "skip"), default="skip",
                             help="多语整段 ASR，局部识别和切换检查始终执行")
        if name == "first":
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--pilot-rows", type=run.positive, help="在旧声学断点同一批录音上对照试跑后退出")
            if native:
                mode.add_argument("--export", action="store_true", help="额外导出首批 B/C，包含标签和原混音路径")
            cmd.add_argument("--pilot-reference", type=Path, help="对照另一工作目录中已完成的同批试跑")
        cmd.add_argument("--overlap-index", type=Path, help="可选的 overlap_bc/index.tsv")
        cmd.add_argument("--report-every", type=run.positive, default=10000, help="按已写入的完整行出报告")
        cmd.add_argument("--align-model", type=Path, default=Path("/data/yb/models/Qwen3-ForcedAligner-0.6B"))
        cmd.add_argument("--ctc-model", type=Path, default=Path("/data/yb/models/mms-300m-1130-forced-aligner"))
        cmd.add_argument("--audio-root", type=Path)
        cmd.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="执行声学标注的设备")
        cmd.add_argument("--shards", type=run.positive, default=256, help="每个等级分片数")
        cmd.add_argument("--prefetch-workers", type=run.nonnegative, default=4, help="每张卡音频预读线程")
        cmd.add_argument("--batch-buffer", type=run.positive, default=2)
        cmd.add_argument("--align-batch-size", type=run.positive, default=192 if native else 128)
        cmd.add_argument("--audio-budget-seconds", type=run.positive, default=3840 if native else run.DEFAULT_BUDGET)
        if name == "finish":
            cmd.add_argument("--returned", type=Path, help="四卡补跑 pack，默认 bc_4gpu_done")
            cmd.add_argument("--abc", type=Path, help="原始分级目录，默认 timestamp_abc")
            if not native:
                cmd.add_argument("--include-a", action="store_true", help="结构通过的 A 也合入主集")
                cmd.add_argument("--max-span-ms", type=run.positive, default=2000, help="SFT 主集最细标注上限")
    args = parser.parse_args(argv)
    base = args.data_dir.resolve()
    args.root = (args.root or base / folder).resolve()
    if args.action == "split":
        v3 = base / "bc_resegment_work_v3"
        args.work = (args.work or (v3 if (v3 / "manifest.json").exists()
                                   else base / "bc_resegment_work_v2")).resolve()
        args.snapshot = (args.snapshot or base / "bc_4gpu_snapshot").resolve()
    else:
        if native and not args.reuse_from:
            args.reuse_from = base / "bc_parallel"
        args.reuse_from = args.reuse_from.resolve() if args.reuse_from else None
        if args.reuse_from and (args.reuse_from == args.root or args.reuse_from in args.root.parents
                                or args.root in args.reuse_from.parents):
            parser.error("--reuse-from 与 --root 需要两个独立目录，如 bc_parallel 和 bc_parallel_v2")
        if getattr(args, "pilot_rows", None) and not args.reuse_from:
            parser.error("--pilot-rows 需要 --reuse-from 指向已暂停的旧任务")
        if getattr(args, "pilot_reference", None):
            args.pilot_reference = args.pilot_reference.resolve()
            if not args.pilot_rows:
                parser.error("--pilot-reference 仅与 --pilot-rows 一起使用")
            if (args.root == args.pilot_reference or args.root in args.pilot_reference.parents
                    or args.pilot_reference in args.root.parents):
                parser.error("--pilot-reference 和 --root 必须指向独立目录")
        args.snapshot = (args.reuse_from or args.root) / "snapshot"
        args.prepared = (args.prepared or base / "timestamp_bc_clean").resolve()
        if args.overlap_index is None:
            default = base / "overlap_bc/index.tsv"
            args.overlap_index = default if default.is_file() else None
        if args.action == "finish":
            args.returned = (args.returned or base / "bc_4gpu_done").resolve()
            args.abc = (args.abc or base / "timestamp_abc").resolve()
    return args


def _settings(args):
    model_files = []
    for model in (args.asr_model, args.align_model, args.ctc_model):
        if model is None:
            continue
        for path in sorted(model.iterdir()):
            if path.is_file() and path.suffix in (".json", ".bin", ".safetensors", ".model", ".txt"):
                model_files.append(fingerprint(path))
    return dict(prepared=str(args.prepared), reuse_from=str(args.reuse_from) if args.reuse_from else None,
                snapshot=sha((args.snapshot / "summary.json").read_bytes()),
                overlap_index=fingerprint(args.overlap_index) if args.overlap_index else None,
                models=model_files, policy=args.alignment_policy,
                similarity=args.similarity, multilingual_global=args.multilingual_global,
                audio_root=str(args.audio_root.resolve()) if args.audio_root else None)


def _check_complete(work, report, index):
    marker = load(work / "complete.json")
    if (marker["index"] != sha(dump(index)) or not report["complete"]
            or report["counts"].get("rows", 0) != index["rows"] or marker["report"] != sha(dump(report))):
        raise ValueError(f"已完成批次的行数或报告不匹配 {work}")
    if not index["rows"]:
        return None
    plan = load(work / "plan.json")
    if marker["plan"] != sha(dump(plan)):
        raise ValueError("已完成批次的标注配置发生变化")
    run.check_inputs(plan)
    run.check_inputs(marker)
    return work, plan


def _phase(args, name, *, launch=True):
    work = args.root / name
    work.mkdir(exist_ok=True)
    folder = args.root / "reports" / name
    if not launch and not (work / "complete.json").exists():
        program = "align_only.py" if args.alignment_policy == phrase_timing.NATIVE else "parallel.py"
        if args.alignment_policy == phrase_timing.SWITCH:
            program = "align_switch.py"
        raise ValueError(f"首批时间戳尚未完成，请先续跑 {program} first")
    phrases = (args.reuse_from / "first/phrases" if name == "first" and args.reuse_from
               else work / "phrases")
    if name == "first" and args.reuse_from and not (phrases / "index.json").is_file():
        raise ValueError(f"旧任务缺少已核验的短语清单 {phrases}，无法复用")
    # A new folder index can supplement a pre-existing unindexed first wave.
    # Never rewrite its phrase files, even when the pilot uses an older plan.
    supplemental = (name == "first" and args.alignment_policy == phrase_timing.SWITCH and args.overlap_index
                    and not load(phrases / "index.json")["overlap_index"])
    index = waves.prepare(args.prepared, args.snapshot, phrases, args.workers,
                          None if supplemental else args.overlap_index, args.returned if name == "rest" else None)
    if supplemental:
        index = dict(index, overlap_index=True)
    pilot_rows = getattr(args, "pilot_rows", None)
    if pilot_rows and (not index["rows"] or (work / "complete.json").exists()):
        raise ValueError("首批为空或已完成，无需再试跑")
    if (work / "complete.json").exists():
        report = load(folder / "latest.json")
        phase = _check_complete(work, report, index)
        print(f"[已完成] {name} 共 {index['rows']:,} 行，直接复用声学断点", flush=True)
        return phase, report
    phase, sources, plan = None, [], None
    if index["rows"]:
        cfg = argparse.Namespace(**vars(args), command="align", work=work, segmented=None, limit=None,
                                 wave_phrases=phrases, supplemental_overlap=args.overlap_index if supplemental else None)
        plan = run.configure(cfg)
        policy = {k: plan.get(k) for k in ("version", "alignment_policy", "multilingual_global", "audio_root",
                                           "audio_map_sha256", "similarity", "asr", "align", "ctc", "mms_fa")}
        pin(args.root / "acoustic_policy.json", policy)
        if pilot_rows:
            from bc_realign import pilot
            return None, pilot.compare(cfg, plan, index)
        monitor = quality.Monitor(work, plan, index, folder, args.report_every)
        report = monitor.run(lambda: run.launch(cfg, plan))
        run.check_inputs(plan)
        sources = [fingerprint(work / "align" / (p["name"] + ".jsonl")) for p in plan["parts"]]
        phase = work, plan
    else:
        stats = quality.Stats(0, index["overlap_index"])
        quality.write(folder, stats, name, complete=True)
        report = stats.summary(True)
    marker = dict(index=sha(dump(index)), plan=sha(dump(plan)), report=sha(dump(report)), sources=sources)
    quality.atomic(work / "complete.json", dump(marker))
    return phase, report


def _verify_and_publish(args, phases):
    from bc_realign import publish, screen_sft

    root = args.root
    realigned, screened = root / "realigned", root / "screened"
    combined = root / "combined"
    combined.mkdir(exist_ok=True)
    plan = waves.final_plan(args.prepared, phases)
    pin(combined / "plan.json", plan)
    if not realigned.exists():
        cfg = argparse.Namespace(work=combined, output=realigned, workers=args.workers)
        run.finish(cfg, plan, jobs=waves.joined_batches(args.prepared, phases, plan["counts"]))
    report = load(realigned / "summary.json")
    if report["plan_sha256"] != sha(dump(plan)) or report["partial"] is not False:
        raise ValueError("已核验结果与两批声学断点不匹配")
    settings = dict(include_a=args.include_a, max_span_ms=args.max_span_ms)
    pin(combined / "screen.json", dict(abc=str(args.abc), status=report["status_sha256"], **settings))
    if not screened.exists():
        publish.publish(args.abc, args.prepared, realigned, screened, args.workers,
                        screen=partial(screen_sft.screen, **settings))
    result = load(screened / "summary.json")
    if (result["status_sha256"] != report["status_sha256"] or any(result[k] != v for k, v in settings.items())
            or not all((screened / f"{name}.jsonl").is_file()
                       for name in ("timestamped", "pending", "review", "structural_only"))):
        raise ValueError("已筛选结果不完整或与核验配置不符")
    print(f"[完成] 主集 {result['timestamped_rows']:,}，单独保留 A {result['structural_only_rows']:,}，"
          f"筛选复核 {result['review_rows']:,}，原待复核 {result['pending_rows']:,}。见 {screened}", flush=True)
    return result


def main(argv=None, *, native=False, switch=False):
    native = native or switch
    args = options(argv, native=True, switch=switch) if native else options(argv)
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    with pipe.exclusive(root):
        if args.action == "split":
            print(f"[原断点] 八卡 {args.work}，四卡 {args.snapshot}", flush=True)
            info = handoff.split(args.work, args.snapshot, root / "snapshot", args.workers)
            if info["remaining"]:
                print(f"[四卡] 复制整个 {root / 'snapshot/remaining'} 到四卡，全程保留八卡原件")
            else:
                print("[四卡] 已无待推理行，无需传包")
            return info
        if (root / "settings.json").is_file() and load(root / "settings.json").get("policy") != args.alignment_policy:
            raise ValueError("检测到旧声学策略，请核对 --alignment-policy，切换策略时用独立 --root 保留原断点")
        info = handoff.snapshot_info(args.snapshot)
        print(f"[声学策略] {args.alignment_policy}，交接快照 {args.snapshot}，新结果 {root}", flush=True)
        print(f"[Overlap 目录索引] {args.overlap_index or '未提供，只另外统计旧标注交叠线索'}", flush=True)
        settings = _settings(args)
        pin(root / "settings.json", settings)
        first, report = _phase(args, "first", launch=args.action == "first")
        if args.action == "first":
            if args.pilot_rows:
                return report
            print(f"[首批完成] {root / 'reports/first/latest.md'}。四卡完成后执行 finish。")
            if native and args.export:
                from bc_realign import native_export
                return native_export.export(args, [first] if first else [], report["counts"]["rows"], final=False)
            return report
        phases = [first] if first else []
        stats = quality.Stats(info["rows"], bool(args.overlap_index))
        stats.absorb(report)
        if info["remaining"]:
            rest, extra = _phase(args, "rest")
            phases.append(rest)
            stats.absorb(extra)
        if stats.counts["rows"] != info["rows"] or _settings(args) != settings:
            raise ValueError("两批合计与原始 B/C 总数不符，或标注期间配置改变")
        quality.write(root / "reports/all", stats, "all", complete=True)
        if native:
            from bc_realign import native_export
            return native_export.export(args, phases, info["rows"], final=True)
        return _verify_and_publish(args, phases)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, IndexError, RuntimeError, ValueError, TypeError) as exc:
        sys.exit(f"[错误] {exc}")
