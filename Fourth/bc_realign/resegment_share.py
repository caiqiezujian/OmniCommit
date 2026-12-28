#!/usr/bin/env python3
"""Split off the untouched tail of a running B/C infer job for a second server.

export, pack and status only read checkpoints. Only merge needs the primary
writer lock. The helper runs the existing infer code with a separate manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from bc_realign import resegment as pipe
from bc_realign.run import dump, fingerprint, load, pin, sha


def checkpoint(work):
    info = pipe.manifest(work)
    cfg = load(work / "inference.json")
    if cfg["manifest"] != sha(dump(info)) or cfg["code"] != pipe.code_id():
        raise ValueError(f"清单或推理版本不匹配，请核对正在运行的 infer 目录 {work}")
    if not (work / "answers").is_dir():
        raise ValueError(f"缺少 answers 目录 {work}")
    return info, cfg, sha(dump(cfg))


def policy(cfg):
    return {k: cfg[k] for k in ("tp", "max_model_len", "retries")}


def model_identity(model):
    """Verify actual contents once per machine. Absolute paths and mtimes may differ."""
    weights = sorted(model.glob("*.safetensors"))
    files = [model / "config.json", *weights]
    local = dict(model=fingerprint(files[0]), weights=[fingerprint(p) for p in weights])
    extras = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json",
              "merges.txt", "chat_template.jinja", "generation_config.json", "special_tokens_map.json")
    files.extend(model / name for name in extras if (model / name).is_file())
    print(f"[模型] 流式核对 {len(files)} 个文件的内容，仅读取，不复制模型", flush=True)
    hashes = {}
    for i, path in enumerate(files, 1):
        before = fingerprint(path)
        if path.suffix == ".safetensors":
            print(f"[模型] {i-1}/{len(weights)}  {path.name}", flush=True)
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                digest.update(block)
        if fingerprint(path) != before:
            raise ValueError(f"校验期间模型文件发生变化 {path}")
        hashes[path.name] = digest.hexdigest()
    return local, sha(dump(hashes))


def bundle_code(stage):
    """Ship just the inference entry point and its Python dependencies."""
    from bc_realign import resegment_response, resegment_vllm  # also imported lazily by workers

    files = {Path(__file__).resolve(), Path(resegment_response.__file__), Path(resegment_vllm.__file__)}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and str(path).endswith(".py"):
            path = Path(path).resolve()
            if path.parent.parent == FOURTH and path.parent.name in ("bc_realign", "fourth_asr", "Data-Scripts"):
                files.add(path)
    for path in files:
        dst = stage / "runtime" / path.relative_to(FOURTH)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)
    (stage / "run_4gpu.py").write_text(
        'from pathlib import Path\nimport sys\n'
        'root = Path(__file__).resolve().parent\n'
        'sys.path.insert(0, str(root / "runtime"))\n'
        'from bc_realign.resegment_share import main\n'
        'if __name__ == "__main__":\n    main(["run", str(root), *sys.argv[1:]])\n',
        encoding="utf-8")


def separate(source, dest):
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("新目录应放在工作目录外面")


def export(work, output, count=None):
    separate(work, output)
    info, cfg, signature = checkpoint(work)
    if "share" in info:
        raise ValueError("请从八卡原始工作目录导出")
    model = Path(cfg["model"][0]).parent
    with pipe.new_dir(output) as stage:
        local, model_hash = model_identity(model)
        if any(cfg[k] != v for k, v in local.items()):
            raise ValueError("八卡模型路径、大小或时间与推理断点不一致")
        # The source process may be writing a shard now. Only take untouched
        # shards at the far end, leaving the front four tasks to its TP groups.
        def untouched(part):
            path = work / "answers" / part["name"]
            return not path.exists() and not path.with_suffix(".tmp").exists()

        available = [p for p in info["parts"] if untouched(p)]
        n = len(available)
        take = count if count is not None else min((n + 2) // 3, n - 4)
        if take <= 0 or take > n - 4:
            raise ValueError(f"尚无结果 {n} 片，给八卡在途任务保留前 4 片，最多可导出 {max(0, n-4)} 片")
        chosen = available[-take:][::-1]
        print(f"[导出] 尚无断点 {n:,} 片，倒序复制 {take:,} 片，"
              f"原分片 {chosen[0]['name']} → {chosen[-1]['name']}", flush=True)
        (stage / "inputs").mkdir()
        parts, rows, jobs = [], 0, 0
        for i, original in enumerate(chosen):
            name = f"{i:06d}.jsonl"
            part = dict(original, name=name, original=original["name"])
            data = (work / "inputs" / original["name"]).read_bytes()
            if sha(data) != part["digest"] or data.count(b"\n") != part["count"]:
                raise ValueError(f"原始输入分片损坏 {original['name']}")
            (stage / "inputs" / name).write_bytes(data)
            parts.append(part)
            rows += part["count"]
            jobs += sum("job" in json.loads(row) for row in data.splitlines())
            if (i + 1) % 50 == 0:
                print(f"[导出] {i+1}/{take} 片，{jobs:,} 个有效输入", flush=True)
        share = dict(parent=signature, model_hash=model_hash, model_dir=str(model),
                     code=cfg["code"], policy=policy(cfg))
        child = dict(version=1, partial=True, rows=rows, jobs=jobs, invalid=rows-jobs,
                     has_index=info.get("has_index", False), parts=parts, share=share)
        (stage / "manifest.json").write_bytes(dump(child))
        bundle_code(stage)
        if not all(untouched(p) for p in chosen):
            raise ValueError("导出期间八卡已经追到所选分片，请重新导出较小范围")
    print(f"[导出完成] 请搬走整个 {output}，共 {jobs:,} 个有效输入。八卡队列未变。")
    return child


def run(args):
    work = args.work
    info = pipe.manifest(work)
    share = info["share"]
    if share["code"] != pipe.code_id():
        raise ValueError("请使用随导出目录携带的推理代码")
    compact = share.get("kind") == "remaining"
    if compact:
        if load(work / "assignment.json") != dict(manifest=sha(dump(info))):
            raise ValueError("补跑包清单已改变，请重新传输")
        for part in info["parts"]:
            if sha((work / "inputs" / part["name"]).read_bytes()) != part["digest"]:
                raise ValueError(f"补跑输入损坏，请重新传输 {part['name']}")
    default = share["model_dir"]
    if (work / "inference.json").is_file():
        default = Path(load(work / "inference.json")["model"][0]).parent
    model = (args.model or Path(default)).expanduser().resolve()
    local, digest = model_identity(model)
    if digest != share["model_hash"]:
        raise ValueError("两台机器的模型或分词器内容不同，请核对 --model")
    pin(work / "verified.json", dict(**local, model_hash=digest))
    settings = share["policy"]
    if compact:
        print(f"[四卡补跑] 共 {len(info['parts'])} 片，{info['rows']:,} 行，"
              f"其中 {share['pending']:,} 行承接旧重试状态", flush=True)
    else:
        print(f"[四卡] 共 {len(info['parts'])} 片，原分片倒序 "
              f"{info['parts'][0]['original']} → {info['parts'][-1]['original']}", flush=True)
    pipe.main(["infer", str(work), "--model", str(model), "--gpus", args.gpus,
               "--tp", str(settings["tp"]), "--max-model-len", str(settings["max_model_len"]),
               "--retries", str(settings["retries"]), "--batch-size", str(args.batch_size),
               "--queue-size", str(args.queue_size), "--gpu-memory", str(args.gpu_memory)])
    if compact:
        print("[四卡补跑完成] 请用本目录 runtime/bc_realign/resegment_share.py pack 打包回传")


def helper(work):
    info, cfg, signature = checkpoint(work)
    share = info.get("share")
    if (not share or share["code"] != cfg["code"] or policy(cfg) != share["policy"]
            or load(work / "verified.json") != dict(model=cfg["model"], weights=cfg["weights"],
                                                    model_hash=share["model_hash"])):
        raise ValueError("请检查四卡任务来源、模型及推理设置")
    return info, signature


def pack(work, output):
    """Take a result-only snapshot, safe even if a helper is still running."""
    separate(work, output)
    info, signature = helper(work)
    compact = info["share"].get("kind") == "remaining"
    saved = []
    with pipe.new_dir(output) as stage:
        (stage / "answers").mkdir()
        for name in ("manifest.json", "inference.json", "verified.json"):
            shutil.copyfile(work / name, stage / name)
        for part in info["parts"]:
            if (work / "answers" / part["name"]).is_file():
                results = pipe.read_result(work, part, signature)
                if compact and any(r.get("pending") for r in results):
                    raise ValueError(f"{part['name']} 仍有待重试行，请先续跑四卡补跑任务")
                pipe.write_result(stage, part, signature, results)
                saved.append(part["name"])
        if compact and len(saved) != len(info["parts"]):
            raise ValueError("四卡补跑尚未完成，请先续跑再打包")
        if not saved:
            raise ValueError("四卡尚未写出结果")
        (stage / "packed.json").write_bytes(dump(dict(manifest=sha(dump(info)), parts=saved)))
    print(f"[打包] 已保存 {len(saved)}/{len(info['parts'])} 个断点，带回整个 {output}")


def paired(info, cfg, parent, other):
    remote, sig = helper(other)
    if remote["share"].get("kind") == "remaining":
        raise ValueError("逐行补跑包请交给 parallel.py finish，不可按原分片合并")
    if remote["share"]["parent"] != parent or remote["share"]["policy"] != policy(cfg):
        raise ValueError("回传包不属于本次八卡推理")
    by_name = {p["name"]: p for p in info["parts"]}
    matches = {}
    for child in remote["parts"]:
        name = child["original"]
        if (name not in by_name or name in matches
                or child != dict(by_name[name], name=child["name"], original=name)):
            raise ValueError(f"分片映射重复或与原始清单不匹配 {name}")
        if (other / "answers" / child["name"]).is_file():
            matches[name] = child
        else:
            matches[name] = None
    return matches, sig


def validate(part, entries, results, retries, *, check_cuts=True):
    for i, (x, y) in enumerate(zip(entries, results, strict=True), 1):
        # Recovery can legitimately schedule a fresh first pass without
        # retry_round. An explicit saved round is always a real retry.
        valid_round = ("retry_round" not in y or
                       type(y["retry_round"]) is int and 1 <= y["retry_round"] <= retries)
        if ("job" not in x and y != dict(error=x["error"], attempts=0, source_error=True)
                or "job" in x and y.get("source_error")
                or ("cuts" in y) == ("error" in y)
                or type(y["attempts"]) is not int or y["attempts"] < 0
                or type(y.get("pending", False)) is not bool
                or y.get("pending") and ("error" not in y or not valid_round)):
            raise ValueError(f"{part['name']} 第 {i} 行结果状态异常")
        if check_cuts and "cuts" in y:
            job = x["job"]
            for j, (block, ends) in enumerate(zip(job["blocks"], y["cuts"], strict=True), 1):
                pipe.text._check(block, job["terms"], ends, j)


def rank(row):
    return 2 if "cuts" in row else 0 if row.get("pending") else 1


def inspect_part(work, part, sig, other, child, foreign, retries, stage):
    name = part["name"]
    current = None
    counts = Counter()
    if (work / "answers" / name).is_file():
        current = pipe.read_result(work, part, sig)
    if child:
        remote = pipe.read_result(other, child, foreign)
        if stage is not None:
            validate(part, pipe.read_part(work, part), remote, retries)
        if current:
            counts["overlap"] = 1
            # Equal quality always keeps the primary answer, including
            # differing but valid cuts. Never regress success to an error.
            best = [b if rank(b) > rank(a) else a for a, b in zip(current, remote, strict=True)]
        else:
            best = remote
        if best != current:
            counts["changed"] = 1
            if stage is not None:
                pipe.write_result(stage, part, sig, best)
        current = best
    if current is None:
        return counts, part.get("original", name)
    counts["passed"] = sum("cuts" in r for r in current)
    counts["pending"] = sum(bool(r.get("pending")) for r in current)
    counts["review"] = sum("error" in r and not r.get("source_error") and not r.get("pending")
                           for r in current)
    return counts, None


def check(work, other=None, stage=None, workers=1):
    info, cfg, sig = checkpoint(work)
    mapping, foreign = paired(info, cfg, sig, other) if other else ({}, None)
    stats = Counter()
    gaps = []
    tasks = ((work, part, sig, other, mapping.get(part["name"]), foreign, cfg["retries"], stage)
             for part in info["parts"])
    pool_size = min(workers, len(info["parts"]))
    for i, (counts, missing) in enumerate(pipe.abc.audit.parallel(inspect_part, tasks, pool_size), 1):
        stats.update(counts)
        if missing:
            gaps.append(missing)
        if i % 100 == 0:
            print(f"[核对] {i}/{len(info['parts'])} 片", flush=True)
    stats["missing"] = len(gaps)
    stats["remaining"] = info["jobs"] - stats["passed"] - stats["review"]
    if stats["remaining"] < stats["pending"] or (not gaps and stats["remaining"] != stats["pending"]):
        raise ValueError("结算行数与清单不匹配")
    if other:
        print(f"[合计] 重叠 {stats['overlap']} 片，四卡可补入或改善 {stats['changed']} 片")
    print(f"[覆盖] 通过 {stats['passed']:,}，最终复核 {stats['review']:,}，"
          f"未覆盖 {len(gaps)} 片，剩余 {stats['remaining']:,} 行（含待重试 {stats['pending']:,}）")
    if gaps:
        print(f"[缺片] 首个 {gaps[0]}，末个 {gaps[-1]}。按实际缺片数判断，区间内可能已有结果。")
    if not gaps and not stats["pending"]:
        if stage is None and other:
            print("[可以收尾] 两边已覆盖全部分片且无待重试行。可停推理，再执行 merge。")
        elif stage is None:
            print("[完成] 本目录无待推理行。")
    elif stage is None:
        print("[未完成] 继续运行，或停机合并后用原 infer 命令补齐。")
    return stats


def merge(work, other, workers=32):
    """Never write to a live master. Validate the entire import before publishing."""
    if "share" in pipe.manifest(work):
        raise ValueError("合并目标必须是八卡原始工作目录")
    with pipe.exclusive(work), TemporaryDirectory(dir=work, prefix=".share-") as temp:
        stage = Path(temp)
        (stage / "answers").mkdir()
        stats = check(work, other, stage, workers)
        for path in (stage / "answers").glob("*.jsonl"):
            os.replace(path, work / "answers" / path.name)
    print("[合并完成] " + ("请用原 infer 命令补齐剩余断点，无需 --retry-failed"
                       if stats["missing"] or stats["pending"] else "已齐，可以执行原 finish 命令"))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (("export", "从运行中的八卡任务末尾导出"), ("run", "在四卡机器独立运行"),
                              ("pack", "四卡仅打包结果"), ("status", "只读检查单机或两边合计进度"),
                              ("merge", "八卡停机后，按原编号合并结果")):
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument("work", type=Path)
        if action in ("export", "pack"):
            cmd.add_argument("output", type=Path)
        if action == "export":
            cmd.add_argument("--parts", type=pipe.positive, help="默认导出未写结果分片的三分之一")
        elif action == "run":
            cmd.add_argument("--model", type=Path)
            cmd.add_argument("--gpus", default="0,1,2,3")
            cmd.add_argument("--batch-size", type=pipe.positive, default=256)
            cmd.add_argument("--queue-size", type=pipe.positive, default=1024)
            cmd.add_argument("--gpu-memory", type=float, default=0.90)
        elif action in ("status", "merge"):
            cmd.add_argument("other", type=Path, nargs="?" if action == "status" else None)
            cmd.add_argument("--workers", type=pipe.positive, default=32 if action == "merge" else 1)
    args = parser.parse_args(argv)
    try:
        if args.action == "export":
            export(args.work, args.output, args.parts)
        elif args.action == "run":
            run(args)
        elif args.action == "pack":
            pack(args.work, args.output)
        elif args.action == "status":
            check(args.work, args.other, workers=args.workers)
        else:
            merge(args.work, args.other, args.workers)
    except (KeyError, OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
