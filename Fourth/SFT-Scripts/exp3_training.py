"""Fourth experiment 3. Training-only hooks for the ms-swift 3.x Megatron backend."""

import json
from functools import wraps
from inspect import signature
from pathlib import Path

import torch
import torch.distributed as dist

from fourth_asr.protocol import SPK_CHANGE, get_protocol

PROJECTORS = ("thinker.audio_tower.proj1", "thinker.audio_tower.proj2")
PEFT_PREFIX = "base_model.model."
WEIGHT = 3


def change_token_id(tokenizer):
    ids = {}
    for token in get_protocol("speaker").tokens:
        idx = tokenizer.convert_tokens_to_ids(token)
        if (
            not isinstance(idx, int)
            or idx == tokenizer.unk_token_id
            or token not in tokenizer.all_special_tokens
            or tokenizer.encode(token, add_special_tokens=False) != [idx]
            or idx in ids.values()
        ):
            raise RuntimeError(f"[exp3] 协议标签没有独立的 Token ID，{token}")
        ids[token] = idx
    return ids[SPK_CHANGE]


def audio_parameters(model):
    """Enforce the exact set of trainable tensors under MCore's multimodal branch."""
    active = {}
    for path in PROJECTORS:
        wrapper = model.visual.get_submodule(path)
        if not hasattr(wrapper, "modules_to_save") or "default" not in wrapper.modules_to_save:
            raise RuntimeError(f"[exp3] 未启用全量音频投影，{path}")
        layer = wrapper.modules_to_save["default"]
        for name, param in layer.named_parameters():
            if not param.requires_grad:
                raise RuntimeError(f"[exp3] 音频投影仍冻结，{path}.{name}")
            active[f"{path}.{name}"] = param
        if f"{path}.weight" not in active:
            raise RuntimeError(f"[exp3] 缺少投影权重，{path}")
    allowed = {id(p) for p in active.values()}
    for name, param in model.visual.named_parameters():
        if param.requires_grad and id(param) not in allowed:
            raise RuntimeError(f"[exp3] 意外解冻了其他音频或视觉参数，{name}")
    return active


def change_scale(labels, change_id, previous):
    # Megatron has already shifted labels and loss_scale together. Do not shift again.
    factor = labels.eq(change_id).float().mul_(WEIGHT - 1).add_(1)
    if previous is not None:
        if previous.shape != labels.shape:
            raise RuntimeError("[exp3] loss_scale 与 labels 形状不一致")
        factor.mul_(previous)
    return factor


def wrap_export(bridge):
    """Keep full audio layers loadable by HF PEFT when exporting a Megatron adapter."""
    export = bridge.export_weights

    @wraps(export)
    def export_weights(*args, **kwargs):
        if not kwargs.get("is_peft_format"):
            yield from export(*args, **kwargs)
            return
        seen = set()
        for key, value in export(*args, **kwargs):
            if key.startswith(tuple(PEFT_PREFIX + p + "." for p in PROJECTORS)):
                # Swift 3.12.1 strips "default" but leaves the audio wrapper in the key.
                key = key.replace(".modules_to_save.default.", ".").replace(".modules_to_save.", ".")
                if key in seen:
                    raise RuntimeError(f"[exp3] 投影权重重复，{key}")
                seen.add(key)
            yield key, value
        # export_weights resets this set on entry. The stock bridge fills it only
        # for language_model modules, then writes adapter_config after iteration.
        bridge._peft_modules_to_save.update(PROJECTORS)

    bridge.export_weights = export_weights


def check_adapter(directory, params):
    """Check the actual exported projection values as well as the PEFT reload contract."""
    from safetensors import safe_open

    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if (config.get("r"), config.get("lora_alpha")) != (32, 128):
        raise RuntimeError("[exp3] 导出的 LoRA Rank 或 Alpha 不符")
    if not set(PROJECTORS).issubset(config.get("modules_to_save") or []):
        raise RuntimeError("[exp3] adapter_config 缺少音频投影层")
    index = directory / "adapter_model.safetensors.index.json"
    shards = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.exists() else None
    for name, param in params.items():
        key = PEFT_PREFIX + name
        path = directory / (shards[key] if shards is not None else "adapter_model.safetensors")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            value = f.get_tensor(key)
            if not torch.equal(value, param.detach().cpu()):
                raise RuntimeError(f"[exp3] 磁盘投影权重与当前模型不一致，{name}")


class Probe:
    """Accumulate checks on-device until the first save, without syncing each microbatch."""

    def __init__(self, trainer):
        if len(trainer.unwrapped_models) != 1:
            raise RuntimeError("[exp3] 该实验使用单流水线阶段")
        self.change_id = change_token_id(trainer.template.tokenizer)
        self.params = audio_parameters(trainer.unwrapped_models[0])
        self.weights = {name: p for name, p in self.params.items() if name.endswith(".weight")}
        self.initial = {name: p.detach().clone() for name, p in self.weights.items()}
        self.grad_norms = {}
        self.handles = []
        for name, p in self.weights.items():
            self.handles.append(p.register_hook(self.gradient_hook(name)))
        self.stats = torch.zeros(2, device=next(iter(self.params.values())).device, dtype=torch.int64)
        self.verified = False
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[exp3] SPK_CHANGE id={self.change_id}, weight={WEIGHT} | "
                f"全量音频投影 {list(self.params)}，共 {sum(p.numel() for p in self.params.values()):,} 个参数",
                flush=True,
            )

    def gradient_hook(self, name):
        def record(grad):
            norm = torch.linalg.vector_norm(grad.detach(), dtype=torch.float32)
            self.grad_norms[name] = torch.maximum(norm, self.grad_norms.get(name, norm))

        return record

    @torch.no_grad()
    def observe(self, output, labels, scale, result):
        # Compare with the real trainer result, including the unweighted denominator.
        valid = labels.ne(-100)
        expected = (output.detach().float() * scale * valid).sum()
        ok = torch.isclose(result[0].detach().float(), expected, rtol=1e-4, atol=1e-5)
        ok = ok & (result[1] == valid.sum()) & torch.isfinite(expected)
        self.stats[0] += (labels.eq(self.change_id) & scale.gt(0)).sum()
        self.stats[1] += (~ok).long().sum()

    @torch.no_grad()
    def verify_training(self):
        if dist.is_initialized():
            dist.all_reduce(self.stats)
        changes, errors = self.stats.tolist()
        if errors or not changes:
            raise RuntimeError(f"[exp3] 未验证到有效的 3 倍监督，切换标签 {changes}，loss 检查异常 {errors}")
        for h in self.handles:
            h.remove()
        for name, param in self.weights.items():
            norm = self.grad_norms.get(name)
            if norm is None or not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"[exp3] 投影未收到有效梯度，{name}")
            if torch.equal(param, self.initial[name]) or not torch.isfinite(param).all():
                raise RuntimeError(f"[exp3] 投影权重无有效更新，{name}")
        self.initial.clear()
        self.verified = True


def install(trainer_cls, is_writer):
    """Extend just this worker's MegatronTrainer. The baseline plugin never imports this file."""
    if getattr(trainer_cls, "_fourth_exp3", False):
        return
    setup = trainer_cls.setup_model_and_optimizer
    loss = trainer_cls.loss_func
    save = trainer_cls.save_checkpoint
    if not {"output_tensor", "labels", "loss_scale"}.issubset(signature(loss).parameters):
        raise RuntimeError("[exp3] 当前 MegatronTrainer.loss_func 接口不匹配")

    @wraps(setup)
    def checked_setup(self, *args, **kwargs):
        result = setup(self, *args, **kwargs)
        self.exp3 = Probe(self)
        wrap_export(self.bridge)
        return result

    @wraps(loss)
    def weighted_loss(self, output_tensor, *, labels, loss_scale=None, **kwargs):
        if output_tensor.shape != labels.shape:
            raise RuntimeError("[exp3] 需要逐 Token 损失，当前输出与标签形状不符")
        probe = self.exp3
        scale = change_scale(labels, probe.change_id, loss_scale)
        result = loss(self, output_tensor, labels=labels, loss_scale=scale, **kwargs)
        if not probe.verified:
            probe.observe(output_tensor, labels, scale, result)
        return result

    @wraps(save)
    def checked_save(self, iteration, *args, **kwargs):
        probe = self.exp3
        if not probe.verified:
            probe.verify_training()
        result = save(self, iteration, *args, **kwargs)
        if is_writer():
            root = Path(self.args.save)
            directory = root / f"checkpoint-{iteration}"
            check_adapter(directory, probe.params)
            report = {
                "checkpoint": directory.name,
                "rank": 32,
                "alpha": 128,
                "spk_change_id": probe.change_id,
                "spk_change_weight": WEIGHT,
                "first_save_change_tokens": probe.stats[0].item(),
                "first_save_loss_errors": probe.stats[1].item(),
                "projector_peak_grad_norms": {k: v.item() for k, v in probe.grad_norms.items()},
                "verified_adapter_tensors": list(probe.params),
            }
            tmp = root / "exp3_verified.json.tmp"
            tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp.replace(root / "exp3_verified.json")
            print(
                f"[exp3] 验证通过 {directory} | SPK_CHANGE ×{WEIGHT} | proj1/proj2 已更新并保存", flush=True
            )
        return result

    trainer_cls.setup_model_and_optimizer = checked_setup
    trainer_cls.loss_func = weighted_loss
    trainer_cls.save_checkpoint = checked_save
    trainer_cls._fourth_exp3 = True
