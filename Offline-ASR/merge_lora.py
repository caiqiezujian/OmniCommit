#!/usr/bin/env python3
"""将一个离线 ASR 的 PEFT LoRA 检查点合并回原始 Qwen3-Omni HF 基座。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output"
TRAIN_DIRS = (OUTPUT / "offline-asr-sft-pack4096", HERE / "outputs/offline-sft")
DEFAULT_BASE = Path("/data/yb/models/Qwen3-Omni-30B-A3B-Instruct")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checkpoint(value: str, roots: tuple[Path, ...]) -> Path:
    """只接受一个检查点。重复的步数需要用户选择训练版本。"""
    if not value.isdecimal():
        path = Path(value).expanduser().resolve(strict=True)
        if not path.is_dir() or not re.fullmatch(r"checkpoint-[0-9]+", path.name):
            raise ValueError("请传训练步数或完整的 checkpoint-N 目录")
        return path
    name = f"checkpoint-{int(value)}"
    paths = set()
    for root in roots:
        for path in (root / name, *root.glob(f"*/{name}")):
            if path.is_dir():
                paths.add(path.resolve())
    if not paths:
        raise ValueError(f"在 {', '.join(map(str, roots))} 下未找到 {name}，可直接传入检查点完整路径")
    if len(paths) != 1:
        raise ValueError(f"有多个 {name}，请改用其中一个完整路径运行\n" + "\n".join(map(str, sorted(paths))))
    return paths.pop()


def shapes(folder: Path, prefix: str) -> dict:
    """只读 safetensors 文件头，同时核对分片和索引的双向对应关系。"""
    from safetensors import safe_open

    single = folder / f"{prefix}.safetensors"
    index = folder / f"{prefix}.safetensors.index.json"
    mapping = None
    files = [single]
    if index.is_file():
        if single.exists():
            raise ValueError(f"同时存在单文件权重和分片索引，请核对 {folder}")
        mapping = read_json(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"权重索引为空或无效 {index}")
        if any(not isinstance(f, str) or Path(f).name != f or not f.endswith(".safetensors")
               for f in mapping.values()):
            raise ValueError(f"权重分片文件名无效 {index}")
        files = [folder / f for f in sorted(set(mapping.values()))]
    result = {}
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"缺少权重 {path}")
        with safe_open(str(path), framework="np") as tensors:
            for key in tensors.keys():
                if key in result or (mapping is not None and mapping.get(key) != path.name):
                    raise ValueError(f"权重重复或与索引不一致 {path} {key}")
                result[key] = tuple(tensors.get_slice(key).get_shape())
    if not result or (mapping is not None and result.keys() != mapping.keys()):
        raise ValueError(f"权重为空或索引中的张量不完整 {folder}")
    return result


def check_pairs(weights: dict, adapter: dict, rank: int) -> None:
    if not adapter or rank < 1:
        raise ValueError("LoRA 权重或秩无效")
    for key, shape in adapter.items():
        match = re.fullmatch(r"base_model\.model\.(thinker\.model\..+)\.lora_([AB])\.weight", key)
        if not match:
            raise ValueError(f"检测到离线文本 LoRA 以外的参数 {key}")
        module, side = match.groups()
        target = weights.get(module + ".weight", ())
        if len(target) != 2:
            raise ValueError(f"基座缺少对应的线性层 {module}")
        if shape != ((rank, target[1]) if side == "A" else (target[0], rank)):
            raise ValueError(f"LoRA 形状不匹配 {key} {shape}")
        other = "B" if side == "A" else "A"
        if f"base_model.model.{module}.lora_{other}.weight" not in adapter:
            raise ValueError(f"缺少配对的 LoRA {other} 权重 {module}")


def preflight(base: Path, adapter: Path, training: dict) -> tuple[dict, dict]:
    config = read_json(base / "config.json")
    if (config.get("model_type") != "qwen3_omni_moe" or config.get("quantization_config")
            or config.get("thinker_config", {}).get("quantization_config")):
        raise ValueError("请使用训练时原始、未量化的 HF Qwen3-Omni 基座")
    if training.get("new_special_tokens") or training.get("template") not in (None, "offline_asr_qwen3_omni"):
        raise ValueError("训练模板或新增词表与 Offline-ASR 不符，请确认选中了离线检查点")
    peft = read_json(adapter / "adapter_config.json")
    if peft.get("peft_type") != "LORA" or peft.get("modules_to_save"):
        raise ValueError("只支持 Offline-ASR 保存的纯 LoRA 检查点")
    for field, key in (("lora_rank", "r"), ("lora_alpha", "lora_alpha")):
        if training.get(field) is not None and training[field] != peft.get(key):
            raise ValueError(f"训练参数 {field} 与 adapter_config.json 不一致")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"缺少训练导出的 {adapter / 'adapter_model.safetensors'}")
    weights = {k: v for k, v in shapes(base, "model").items() if k.startswith("thinker.")}
    vocab = config["thinker_config"]["text_config"]["vocab_size"]
    for key in ("thinker.model.embed_tokens.weight", "thinker.lm_head.weight"):
        if key not in weights or weights[key][0] != vocab:
            raise ValueError(f"基座词表与权重不符 {key}")
    if not any(k.startswith("thinker.audio_tower.") for k in weights):
        raise ValueError("基座缺少音频编码器")
    pairs = shapes(adapter, "adapter_model")
    check_pairs(weights, pairs, peft["r"])
    return weights, pairs


def processor_info(processor) -> tuple:
    tokenizer = processor.tokenizer
    extractor = processor.feature_extractor
    return (tokenizer.get_vocab(), tokenizer.eos_token_id, tokenizer.pad_token_id,
            extractor.sampling_rate, extractor.feature_size, extractor.hop_length, extractor.n_fft,
            extractor.n_samples, processor.chat_template)


def export(base: Path, adapter: Path, stage: Path, pairs: dict, processor, device_map: str) -> None:
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration

    # 只加载语音输入和文本输出所需的 Thinker，与训练时 ENABLE_AUDIO_OUTPUT=0 一致。
    config = Qwen3OmniMoeConfig.from_pretrained(base, local_files_only=True)
    config.enable_audio_output = False
    print(f"[加载] device_map={device_map}，可见 GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '默认')}")
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        base, config=config, dtype=torch.bfloat16, device_map=device_map, local_files_only=True)
    tuned = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
    # PEFT 匹配不全时可能只发警告。逐项检查，防止导出部分合并的模型。
    loaded = get_peft_model_state_dict(tuned, save_embedding_layers=False)
    if {k: tuple(v.shape) for k, v in loaded.items()} != pairs:
        raise ValueError("PEFT 实际挂载的 LoRA 层与检查点不一致")
    del loaded
    print(f"[合并] 共 {len(pairs) // 2:,} 个线性层，检查合并权重中的非有限值")
    merged = tuned.merge_and_unload(safe_merge=True)
    print("[保存] 写入 BF16 模型、分词器和音频处理器")
    merged.save_pretrained(stage, safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(stage)
    # WhisperFeatureExtractor 重新保存时可能把原始 n_samples 写成默认 30 秒。
    # 离线训练没有改变音频预处理配置，保留原文件和旧版对话模板。
    for name in ("preprocessor_config.json", "chat_template.json"):
        if (base / name).is_file():
            shutil.copyfile(base / name, stage / name)


def verify(stage: Path, expected: dict, original_processor: tuple) -> None:
    from transformers import AutoProcessor, AutoTokenizer

    cfg = read_json(stage / "config.json")
    if cfg.get("model_type") != "qwen3_omni_moe" or cfg.get("enable_audio_output") is not False:
        raise ValueError("导出模型的类型或语音输出设置错误")
    actual = shapes(stage, "model")
    if actual != expected:
        missing = next((k for k, v in expected.items() if actual.get(k) != v), None)
        extra = next((k for k in actual if k not in expected), None)
        raise ValueError(f"合并后 Thinker 权重不完整或有额外张量 {missing or extra}")
    saved = AutoProcessor.from_pretrained(stage, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(stage, local_files_only=True)
    if (processor_info(saved) != original_processor
            or tokenizer.get_vocab() != saved.tokenizer.get_vocab()
            or tokenizer.eos_token_id != saved.tokenizer.eos_token_id):
        raise ValueError("合并后词表、结束标记或音频处理参数与基座不一致")


def run(args) -> None:
    roots = (args.train_dir,) if args.train_dir else TRAIN_DIRS
    adapter = checkpoint(args.checkpoint, roots)
    training = read_json(adapter / "args.json") if (adapter / "args.json").is_file() else {}
    base = Path(args.base or training.get("model") or DEFAULT_BASE).expanduser().resolve(strict=True)
    output = args.output_root.resolve() / adapter.name
    print(f"[基座] {base}\n[LoRA] {adapter}\n[输出] {output}")
    if not args.check_only:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"输出已存在，换用新的 MERGE_DIR 以免覆盖 {output}")
        if base in output.parents or adapter in output.parents:
            raise ValueError("合并结果不能写入基座或 LoRA 目录")
    weights, pairs = preflight(base, adapter, training)
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    original_processor = processor_info(processor)
    print(f"[预检通过] Thinker 张量 {len(weights):,} 个，LoRA 权重 {len(pairs) // 2:,} 对")
    if args.check_only:
        return

    # 同一文件系统内原子发布，失败只清理本次创建的临时目录。
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{adapter.name}-") as tmp:
        stage = Path(tmp) / "model"
        export(base, adapter, stage, pairs, processor, args.device_map)
        print("[校验] 回读模型分片、词表、结束标记和音频配置")
        verify(stage, weights, original_processor)
        info = {"base": str(base), "adapter": str(adapter), "lora_pairs": len(pairs) // 2,
                "thinker_tensors": len(weights)}
        (stage / "merge_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"导出期间目标目录已被占用 {output}")
        stage.rename(output)
    print(f"[合并完成] {output}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="单个训练步数，如 200，或 checkpoint-N 的完整路径")
    parser.add_argument("--base", type=Path, help="原始 HF 基座，默认取训练时 args.json 的 model")
    parser.add_argument("--train-dir", type=Path, help="训练输出目录或其中一个版本目录")
    parser.add_argument("--output-root", type=Path, default=OUTPUT / "offline-asr-merged", help="合并输出根目录")
    parser.add_argument("--device-map", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--check-only", action="store_true", help="仅检查输入，不加载完整模型，不写出结果")
    args = parser.parse_args(argv)
    try:
        run(args)
    except Exception as exc:
        print(f"[合并失败] {type(exc).__name__} {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
