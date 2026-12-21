"""根据实际 Packing 包数规划单轮训练，并启动单机 Megatron SFT。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from offline_cache import PLUGIN, TEMPLATE, read_manifest


def choose_batch(packs: int, unit: int, target: int, override: int = 0) -> int:
    """一轮完整更新数为 packs // global_batch，优先接近目标，其次减少尾批。"""
    if min(unit, target) < 1 or packs < unit:
        raise ValueError(f"{packs} 包不足一个微批，或参数无效，微批总包数 {unit}，目标步数 {target}")
    if override:
        if override < 1 or override > packs or override % unit:
            raise ValueError(f"GLOBAL_BATCH 须为 {unit} 的正整数倍，且不超过 {packs}")
        return override
    # 实际可选范围只需考虑目标附近，以及恰好达到该步数时的最大合法批量。
    lower = max(unit, packs // (target * unit) * unit)
    candidates = [lower]
    if lower + unit <= packs:
        candidates.append(lower + unit)
    return min(candidates, key=lambda size: (abs(packs // size - target), packs % size))


def count_packs(cache: Path, meta: dict, limit: int) -> int:
    import binpacking  # 先在主进程确认依赖，避免打包子进程导入失败后一直等队列。
    from datasets import load_from_disk
    from swift.llm.dataset.utils import PackingDataset

    data = load_from_disk(str(cache))
    if len(data) != meta["rows"] or set(data.column_names) != {"messages", "audios", "length"}:
        raise ValueError("缓存行数或字段与离线 SFT 清单不符")
    lengths = list(data["length"])
    if min(lengths) < 1 or sum(lengths) != meta["total_tokens"] or max(lengths) != meta["max_length"]:
        raise ValueError("缓存长度与清单不符")
    if max(lengths) > limit:
        bad = [i for i, n in enumerate(lengths, 1) if n > limit]
        raise ValueError(f"有 {len(bad)} 条超过 PACK_LENGTH={limit}，前几条序号 {bad[:5]}，"
                         f"最长 {max(lengths)}。请增大 PACK_LENGTH 后直接运行 train，无需重建缓存。")
    # 3.12.1 的 --cached_dataset 保留缓存顺序。与训练使用同一个打包器和单进程分组。
    # 仅访问长度列，不会把音频读入内存。
    packed = PackingDataset(SimpleNamespace(max_length=limit), data, packing_length=limit, packing_num_proc=1)
    if sum(map(len, packed.packed_idx)) != len(data) or max(packed.packed_length) > limit:
        raise ValueError("打包后出现录音条数不一致或超长包")
    return len(packed)


def megatron_command(args, world: int, batch: int) -> list[str]:
    return [
        sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(world), "--nnodes", "1",
        "--master_port", os.environ.get("MASTER_PORT", "29571"), "--module", "swift.cli._megatron.sft",
        "--model", str(args.model), "--load", str(args.mcore), "--external_plugins", str(PLUGIN),
        "--template", TEMPLATE,
        "--cached_dataset", str(args.cache), "--split_dataset_ratio", "0", "--strict", "true",
        "--train_type", "lora", "--lora_rank", "8", "--lora_alpha", "32", "--target_modules", "all-linear",
        "--freeze_llm", "false", "--freeze_vit", "true", "--freeze_aligner", "true",
        "--loss_scale", "default", "--finetune", "true",
        "--packing", "true", "--padding_free", "true", "--packing_num_proc", "1",
        "--max_length", str(args.pack_length), "--packing_length", str(args.pack_length),
        "--attention_backend", "flash", "--sequence_parallel", "true",
        "--expert_model_parallel_size", "2", "--moe_permute_fusion", "true", "--moe_grouped_gemm", "true",
        "--moe_shared_expert_overlap", "true", "--moe_aux_loss_coeff", "1e-3",
        "--micro_batch_size", str(args.micro_batch), "--global_batch_size", str(batch),
        "--recompute_granularity", "full", "--recompute_method", "uniform", "--recompute_num_layers", "1",
        "--cross_entropy_loss_fusion", "false", "--vit_gradient_checkpointing", "true",
        "--lr", "1e-4", "--lr_warmup_fraction", "0.05", "--min_lr", "1e-5", "--max_epochs", "1",
        "--save", str(args.output), "--save_interval", str(args.save_interval), "--eval_interval", "1000000",
        "--save_safetensors", "true", "--merge_lora", "false", "--no_save_optim", "true",
        "--no_save_rng", "true", "--num_workers", "4", "--dataloader_prefetch_factor", "1",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "model", "mcore", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu-ids", required=True)
    parser.add_argument("--pack-length", type=int, default=4096)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--global-batch", type=int, default=0)
    parser.add_argument("--target-steps", type=int, default=200)
    parser.add_argument("--save-interval", type=int, default=20)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    devices = [device.strip() for device in args.gpu_ids.split(",")]
    world = len(devices)
    if world % 2 or len(set(devices)) != world or any(not d.isdecimal() for d in devices):
        parser.error("GPU_IDS 需填写偶数张互不重复的 GPU 编号，当前 EP=2")
    if min(args.pack_length, args.micro_batch, args.target_steps, args.save_interval) < 1:
        parser.error("打包长度、微批大小、目标步数和保存间隔必须为正数")
    if not args.plan_only and not args.mcore.is_dir():
        parser.error(f"找不到 MCore 权重目录 {args.mcore}")
    # 规划进程不占用显卡。exec 后训练使用指定的 GPU。
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        meta = read_manifest(args.cache, args.model)
        print(f"[缓存来源] {meta['source']['path']}", flush=True)
        packs = count_packs(args.cache, meta, args.pack_length)
        # 单机，TP=PP=CP=1。EP 只划分专家，不从普通数据并行度中再除一次。
        unit = world * args.micro_batch
        batch = choose_batch(packs, unit, args.target_steps, args.global_batch)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    steps, tail = divmod(packs, batch)
    print(f"[打包] {meta['rows']:,} 条录音 → {packs:,} 包，长度上限 {args.pack_length}，"
          f"填充率 {meta['total_tokens'] / (packs * args.pack_length):.1%}")
    print(f"[训练] {world} 卡 × 每卡 {args.micro_batch} 包 × 累积 {batch // unit} 次，"
          f"global_batch_size={batch}，1 epoch 预计 {steps} 步，末尾不足一次更新的包数 {tail}",
          flush=True)
    if not args.plan_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        os.execv(sys.executable, megatron_command(args, world, batch))


if __name__ == "__main__":
    main()
