"""用原生 Qwen3-Omni 训练模板预计算完整录音的 Packing 长度。"""
from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

from records import iter_records

MANIFEST = "offline_asr.json"
TEMPLATE = "offline_asr_qwen3_omni"
PLUGIN = Path(__file__).resolve().with_name("offline_omni_template.py")


def signature(model: Path) -> dict:
    swift = version("ms-swift")
    if swift.split("+")[0] != "3.12.1":
        raise ValueError(f"当前 ms-swift={swift}，请使用原 MCore 训练环境 ms-swift 3.12.1")
    if not (model / "config.json").is_file():
        raise ValueError(f"找不到 HF 基座配置 {model / 'config.json'}")
    # 只核对会改变编码结果的配置和词表，不读模型权重。
    digest = hashlib.sha256()
    digest.update(PLUGIN.read_bytes())
    for name in ("config.json", "preprocessor_config.json", "processor_config.json", "tokenizer_config.json",
                 "tokenizer.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"):
        file = model / name
        if file.is_file():
            digest.update(name.encode())
            digest.update(file.read_bytes())
    return dict(format=1, template=TEMPLATE, ms_swift=swift, transformers=version("transformers"),
                processor_sha256=digest.hexdigest())


def source_info(source: Path) -> dict:
    stat = source.stat()
    return dict(path=str(source), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def read_manifest(cache: Path, model: Path) -> dict:
    for name in (MANIFEST, "state.json", "dataset_info.json"):
        if not (cache / name).is_file():
            raise ValueError(f"缺少 {cache / name}，请先构建离线 ASR 缓存")
    meta = json.loads((cache / MANIFEST).read_text(encoding="utf-8"))
    if meta["encoding"] != signature(model):
        raise ValueError("缓存与当前基座处理器、模板或环境不一致，请换 CACHE_DIR 重新计算")
    return meta


@lru_cache(maxsize=1)
def load_template(model: str):
    import torch
    from swift.llm import get_model_tokenizer, get_template
    import offline_omni_template  # 注册与训练相同的整段录音模板

    torch.set_num_threads(1)
    weights, processor = get_model_tokenizer(model, model_type="qwen3_omni", load_model=False)
    if weights is not None:
        raise RuntimeError("缓存阶段仅加载处理器")
    template = get_template(TEMPLATE, processor, max_length=None, truncation_strategy="raise",
                            padding_free=True, loss_scale="default")
    template.set_mode("train")
    template.use_megatron = template.packing = True
    return template


def check_labels(encoded, tokenizer, text: str):
    """验证原文（含换行）和结束标记被监督，提示与音频不参与损失。"""
    ids, labels = encoded["input_ids"], encoded["labels"]
    start = next((i for i, label in enumerate(labels) if label != -100), len(labels))
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    if len(ids) != len(labels) or start < len(header) or ids[start - len(header):start] != header:
        raise ValueError("监督起点与 assistant 正文不匹配")
    stop = ids.index(tokenizer.convert_tokens_to_ids("<|im_end|>"), start)
    if labels[start:stop + 1] != ids[start:stop + 1]:
        raise ValueError("assistant 正文或结束标记没有完整参与监督")
    if text == "":
        weights = encoded.get("loss_scale")
        if (start != stop or any(label != -100 for label in labels[start + 1:])
                or (weights is not None and not weights[start] > 0)):
            raise ValueError("静音样本必须只监督一个 <|im_end|>")
        return
    if start == stop or tokenizer.encode(text, add_special_tokens=False) != ids[start:stop]:
        raise ValueError("编码后的转录正文与原始 assistant 不符")


def measure(row, index: int, model: str) -> dict:
    audio = row["audios"][0]
    try:
        if not Path(audio).is_file():
            raise FileNotFoundError(audio)
        template = load_template(model)
        encoded = template.encode(dict(row), return_length=True)
        check_labels(encoded, template.tokenizer, row["messages"][1]["content"])
        length = len(encoded["input_ids"])
        if length != encoded["length"]:
            raise ValueError("模板返回的编码长度不一致")
        return {"length": length}
    except Exception as exc:
        raise ValueError(f"第 {index + 1} 条录音 {audio} 编码失败：{exc}") from exc


def verify_pack(data, template):
    """真实回读缓存，确认打包没有改变音频条数、标签和分段位置。"""
    encoded = []
    for i in range(min(2, len(data))):
        row = data[i]
        sample = template.encode(row, return_length=True)
        if sample["length"] != row["length"]:
            raise ValueError(f"缓存第 {i + 1} 条长度与重新编码不一致")
        encoded.append(sample)
    expected = [label for ex in encoded for label in ex["labels"]]
    positions = [i for ex in encoded for i in range(ex["length"])]
    batch = template.data_collator([encoded])
    if (batch["labels"].tolist() != [expected] or batch["text_position_ids"].tolist() != [positions]
            or batch["input_features"].shape[0] != len(encoded)):
        raise ValueError("Packing 回读检查失败，请核对音频、监督标签或样本边界")


def positives(path: str):
    for _, row in iter_records(Path(path)):
        yield {**row, "silence": row["messages"][1]["content"] == ""}


def probe_indices(count: int, first_silent, first_spoken):
    """优先用一条转录和一条静音做打包预检。只有一类时仍检查前两条。"""
    if first_silent >= 0 and first_spoken >= 0:
        return sorted([first_silent, first_spoken])
    return list(range(min(2, count)))


def build(source: Path, model: Path, cache: Path, workers: int):
    import multiprocess
    import pyarrow.compute as pc
    from datasets import Dataset, load_from_disk

    if workers < 1:
        raise ValueError("CACHE_WORKERS 必须为正数")
    source = source.resolve(strict=True)
    info = source_info(source)
    if cache.exists():
        meta = read_manifest(cache, model)
        if meta["source"] != info:
            raise ValueError("训练文件已变化，请为新数据指定另一个 CACHE_DIR")
        print(f"[复用] {meta['rows']:,} 条，含静音 {meta['silence_rows']:,} 条，{cache}")
        return
    encoding = signature(model)
    cache.parent.mkdir(parents=True, exist_ok=True)
    # 每个进程按需加载一个 CPU 处理器，Arrow 中只存文本、音频路径和长度。
    multiprocess.set_start_method("spawn", force=True)
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix=".offline-") as workspace:
        data = Dataset.from_generator(positives, gen_kwargs={"path": str(source)}, cache_dir=workspace)
        flags = data.data.column("silence")
        silent = pc.sum(flags).as_py()
        indices = probe_indices(len(data), pc.index(flags, True).as_py(), pc.index(flags, False).as_py())
        del flags
        data = data.remove_columns("silence")
        print(f"[缓存] 共 {len(data):,} 条，非空转录 {len(data) - silent:,} 条，静音 {silent:,} 条，"
              f"CPU 进程 {min(workers, len(data))}，{source}")
        # 在几十万条音频开始处理前发现模板或多模态打包接口不兼容。
        probe = []
        for i in indices:
            row = data[i]
            probe.append({**row, **measure(row, i, str(model))})
        verify_pack(probe, load_template(str(model)))
        print(f"[预检] 样本序号 {[i + 1 for i in indices]}，音频长度、监督目标及打包边界通过")
        # 避免 datasets 对已经预热的处理器和虚拟模型做序列化指纹计算。
        fingerprint = hashlib.sha256(json.dumps([info, encoding], sort_keys=True).encode()).hexdigest()[:32]
        if workers > 1:
            load_template.cache_clear()
        data = data.map(measure, with_indices=True, fn_kwargs={"model": str(model)},
                        num_proc=min(workers, len(data)), load_from_cache_file=False, new_fingerprint=fingerprint,
                        desc="校验音频并计算训练长度")
        if source_info(source) != info:
            raise ValueError("计算期间输入文件发生变化，已停止写入")
        lengths = data["length"]
        meta = dict(source=info, encoding=encoding, rows=len(data), silence_rows=silent, max_length=max(lengths),
                    total_tokens=sum(lengths))
        staged = Path(workspace) / "ready"
        data.save_to_disk(str(staged))
        del data
        saved = load_from_disk(str(staged))
        if len(saved) != meta["rows"] or set(saved.column_names) != {"audios", "messages", "length"}:
            raise ValueError("缓存回读的行数或字段不符")
        verify_pack([saved[i] for i in indices], load_template(str(model)))
        del saved
        (staged / MANIFEST).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staged.rename(cache)
    print(f"[完成] 共 {meta['rows']:,} 条，最长 {meta['max_length']:,} token，已保存 {cache}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    build(args.source, args.model.resolve(), args.cache.resolve(), args.workers)
