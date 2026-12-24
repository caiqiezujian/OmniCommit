#!/usr/bin/env python3
"""Build an ms-swift 3.x --cached_dataset from Fourth's recast JSONL, on CPU."""
import argparse
from copy import deepcopy
from functools import lru_cache
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.history_intervention import (
    V3_TOKEN_FIELDS, V3_TURN_LIMITS, history_location, mask_history_text, validate_intervention,
    validate_v3_totals,
)
from fourth_asr.training_audio import SAMPLE_RATE
from fourth_asr.training_prompt import ENTITY_PREFIX, audio_user_prefix

AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD = "<|audio_pad|>"


class LengthCounter:
    def __init__(self, template, tokenizer):
        self.template = template
        self.tokenizer = tokenizer
        self.start, self.end, self.pad = (
            tokenizer.convert_tokens_to_ids(tag) for tag in (AUDIO_START, AUDIO_END, AUDIO_PAD))
        if (tokenizer.encode(AUDIO_START + AUDIO_END, add_special_tokens=False) != [self.start, self.end]
                or self.pad != template.config.thinker_config.audio_token_id):
            raise ValueError("Unsupported Qwen3-Omni audio tokens in this checkpoint")
        if template.sampling_rate != SAMPLE_RATE:
            raise ValueError("Fourth virtual chunks require a 16 kHz processor")
        self.audio_token_count = lru_cache(maxsize=32768)(self._measure_audio_tokens)

    def _measure_audio_tokens(self, samples, longest):
        import numpy as np
        # Match the native processor's batch padding, also for a short final chunk.
        audio = [np.zeros(samples, dtype=np.float32)]
        if samples < longest:
            audio.append(np.zeros(longest, dtype=np.float32))
        features = self.template.processor(text="", audio=audio, images=None, videos=None,
                                           do_resize=True, return_tensors="pt")
        frames = features["feature_attention_mask"].sum(dim=1)
        return int(self.template._get_feat_extract_output_lengths(frames)[0])

    def count(self, row, *, verify=False):
        messages = []
        chunks = []
        audios = row["audios"]
        if not isinstance(audios, list) or not audios:
            raise ValueError("Expected Fourth virtual audio references")
        for msg in row["messages"]:
            content = msg["content"]
            if msg["role"] == "user" and "<audio>" in content:
                prefix = audio_user_prefix(content, row["messages"][0]["content"])
                if len(chunks) >= len(audios):
                    raise ValueError("More audio placeholders than audio references")
                ref = decode_chunk_ref(audios[len(chunks)])
                samples = round(ref["input_seconds"] * SAMPLE_RATE)
                if samples < max(160, round((ref["end"] - ref["start"]) * SAMPLE_RATE)):
                    raise ValueError("Invalid padded Fourth chunk duration")
                chunks.append(samples)
                content = prefix + AUDIO_START + AUDIO_END
            elif any(tag in content for tag in ("<audio>", AUDIO_START, AUDIO_END, AUDIO_PAD)):
                raise ValueError("Unexpected audio marker in Fourth messages")
            messages.append(dict(msg, content=content))
        if len(chunks) != len(audios):
            raise ValueError("Number of audio turns differs from number of references")
        meta = row.get("history_intervention")
        if meta is not None:
            replies = [m["content"] for m in messages if m["role"] == "assistant"]
            turns = validate_intervention(meta, replies, len(audios))
        # Use the actual training template for chat wrappers, EOS and all text.
        encoded = self.template.encode({"messages": messages})
        if meta is not None:
            # Run the training hook on every translated row, including ones outside the
            # native audio probes. The audio placeholders never occur inside replies.
            mask_history_text(encoded, self.tokenizer, replies, turns, recovery_turn=meta["recovery_turn"], meta=meta)
        ids = list(encoded["input_ids"])
        starts = [i for i, token in enumerate(ids) if token == self.start]
        if len(starts) != len(chunks) or any(ids[i + 1:i + 2] != [self.end] for i in starts):
            raise ValueError("Training template changed its audio wrapper layout")
        longest = max(chunks)
        counts = [self.audio_token_count(n, longest) for n in chunks]
        length = len(ids) + sum(counts)
        if verify:
            native = self.template.encode(deepcopy(cache_row(row, length)), return_length=True)
            expected = []
            offset = 0
            for pos, n in zip(starts, counts):
                expected.extend(ids[offset:pos + 1])
                expected.extend([self.pad] * n)
                offset = pos + 1
            expected.extend(ids[offset:])
            if length != native["length"] or expected != list(native["input_ids"]):
                raise ValueError(f"Fast/native token sequences differ (lengths {length}/{native['length']})")
            if meta is not None:
                from audit_encoded_lengths import check_assistant_turns
                check_assistant_turns(row["messages"], native, self.tokenizer, intervention=meta)
        return length


def load_counter(model, tokens):
    import torch
    from audit_encoded_lengths import load_template
    torch.set_num_threads(1)
    template, tokenizer, _ = load_template(Path(model), tokens, packing=True)
    return LengthCounter(template, tokenizer)


def read_range(path, start, stop):
    """Assign a physical line to the range containing its first byte."""
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            if f.read(1) != b"\n":
                f.readline()
        while f.tell() < stop:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if line.strip():
                try:
                    yield offset, json.loads(line)
                except (UnicodeError, ValueError) as exc:
                    raise ValueError(f"Invalid JSON at byte {offset}: {exc}") from exc


def cache_row(row, length):
    # None for ordinary rows keeps a uniform Arrow schema in mixed batches and across workers.
    return {"messages": row["messages"], "audios": row["audios"], "length": length,
            "history_intervention": row.get("history_intervention")}


def check_history_packing(counter, rows):
    """Check the training reader, not just the pre-Arrow JSONL, including the next clean reply."""
    plain = next((r for r in rows if r["history_intervention"] is None), None)
    checked = set()
    for row in rows:
        meta = row["history_intervention"]
        if meta is not None and meta.get("mode") not in checked:
            _check_history_pair(counter, row, plain or row)
            checked.add(meta.get("mode"))
    return checked


def has_entities(row):
    return any(m["role"] == "user" and m["content"].startswith(ENTITY_PREFIX) for m in row["messages"])


def check_entity_inputs(counter, row, encoded):
    """确认热词确实到达训练模板对应的音频前，并且不会当作待预测的答案。"""
    ids, labels = list(encoded["input_ids"]), list(encoded["labels"])
    weights = encoded.get("loss_scale")
    begin = counter.tokenizer.convert_tokens_to_ids("<|im_start|>")
    starts = [i for i, token in enumerate(ids) if token == counter.start]
    users = [m["content"] for m in row["messages"] if m["role"] == "user" and "<audio>" in m["content"]]
    if len(starts) != len(users) or len(ids) != len(labels):
        raise ValueError("热词检查时音频轮数或标签长度不一致")
    for turn, (pos, content) in enumerate(zip(starts, users), 1):
        if not content.startswith(ENTITY_PREFIX):
            continue
        left = next((j for j in range(pos - 1, -1, -1) if ids[j] == begin), None)
        if left is None:
            raise ValueError(f"热词第 {turn} 轮缺少用户消息起点")
        text = counter.tokenizer.decode(ids[left+1:pos], skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
        if not text.endswith(content[:-len("<audio>")]):
            raise ValueError(f"热词第 {turn} 轮丢失或被改写")
        if any(t != -100 for t in labels[left:pos]) or (
                weights is not None and any(float(w) != 0 for w in weights[left:pos])):
            raise ValueError(f"热词第 {turn} 轮错误地参与了答案监督")


def _check_history_pair(counter, first, other):
    from audit_encoded_lengths import check_assistant_turns

    examples = []
    for row in (first, other):
        encoded = counter.template.encode(deepcopy(row), return_length=True)
        if len(encoded["input_ids"]) != row["length"]:
            raise ValueError("Stored length differs from native encoding after history intervention")
        meta = row["history_intervention"]
        if has_entities(row):
            check_entity_inputs(counter, row, encoded)
        masked = check_assistant_turns(row["messages"], encoded, counter.tokenizer, intervention=meta)
        if meta:
            print(f"[干预检查] 第 {meta['masked_turns']} 轮仅屏蔽译文正文 {masked} token，"
                  f"第 {meta['recovery_turn']} 轮及后续回复正常监督", flush=True)
        examples.append(encoded)
    keys = ["input_ids", "labels"]
    if any(ex.get("loss_scale") is not None for ex in examples):
        keys.append("loss_scale")
    expected = {k: [t for ex in examples for t in ex[k]] for k in keys}
    # Exercise the same padding-free collator as a training batch, including packing_row.
    packed = counter.template.data_collator([examples])
    for key, values in expected.items():
        if key not in packed or packed[key].tolist() != [values]:
            raise ValueError(f"History intervention changed {key} during packing")
    print("[干预检查] 缓存回读和 packing 后监督位置一致", flush=True)


def generate_rows(ranges, source, model, tokens_json, verify_intervention_audio=False, aligned=None, v3=None):
    counter = load_counter(model, json.loads(tokens_json))
    for start, stop in ranges:
        for offset, row in read_range(source, start, stop):
            try:
                meta = row.get("history_intervention")
                if meta is not None and aligned is not None and ("train_line" in meta) != aligned:
                    raise ValueError("Mixed legacy and aligned intervention rows")
                if meta is not None and v3 is not None and (meta.get("version") == 3) != v3:
                    raise ValueError("Mixed v3 and older intervention rows")
                length = counter.count(row, verify=verify_intervention_audio and meta is not None)
            except Exception as exc:
                where = history_location(row.get("history_intervention"), row.get("audios"))
                raise ValueError(f"Cache check failed at byte {offset}, {where}: {exc}") from exc
            # Recast metadata is audit-only. Preserve the training inputs verbatim.
            yield cache_row(row, length)


def run(args):
    from datasets import Dataset, Features, Value, load_from_disk
    import pyarrow.compute as pc
    import multiprocess
    from fourth_asr.sft_checks import read_tokens

    swift_version = version("ms-swift")
    if swift_version.split(".")[0] != "3":
        raise ValueError("Use the same ms-swift 3.x environment as Fourth/train_sft.sh")
    from swift.llm.infer import get_cached_dataset  # Verify the installed training API.
    if not callable(get_cached_dataset):
        raise RuntimeError("This ms-swift build lacks cached dataset support")
    source = args.dataset.resolve(strict=True)
    model = args.model.resolve(strict=True)
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    token_path = args.tokens_file or Path(str(source) + ".tokens.txt")
    read_tokens(token_path)
    tokens = token_path.read_text(encoding="utf-8-sig").splitlines()
    source_stat = source.stat()
    size = source_stat.st_size
    limit = getattr(args, "max_length", 4096)
    if not size or min(args.workers, args.verify_rows, limit) < 1:
        raise ValueError("Need a nonempty JSONL, positive max length, workers and verified rows")
    workers = min(args.workers, size)
    native_all = getattr(args, "verify_intervention_audio", False)
    print(f"[prepare] ms-swift={swift_version} | device=cpu | workers={workers}", flush=True)

    # Isolate the CPU workers from thread pools initialized during the native checks.
    multiprocess.set_start_method("spawn", force=True)
    counter = load_counter(str(model), tokens)
    samples = {}
    points = []
    # 稀疏词表也要进入一次原生编解码对照，不能只抽到普通 <audio> 轮。
    preflight = Path(str(source) + ".preflight.json")
    entity_report = Path(str(source) + ".entities.json")
    audit = None
    if preflight.is_file():
        info = json.loads(preflight.read_text(encoding="utf-8"))
        if (info.get("source_size"), info.get("source_mtime_ns")) == (size, source_stat.st_mtime_ns):
            audit = info
            points.extend(info["first_offsets"][k] for k in ("entity", "plain") if k in info["first_offsets"])
        else:
            print("[提示] 预检后数据已变化，建议重新运行 check_train_prompt.py", flush=True)
    elif entity_report.is_file():
        entities = json.loads(entity_report.read_text(encoding="utf-8"))
        if entities.get("output_jsonl") == str(source) and entities.get("first_hint_offset") is not None:
            points.append(entities["first_hint_offset"])
    report_path = source.parent / "intervention_stats.json"
    stats = None
    if report_path.is_file():
        info = json.loads(report_path.read_text(encoding="utf-8"))
        if info.get("output_jsonl") == str(source):
            stats = info
            points.extend(info[k] for k in ("first_intervention_offset", "first_plain_offset")
                          if info.get(k) is not None)
    points.extend(i * size // args.verify_rows for i in range(args.verify_rows))
    for point in points:
        item = next(read_range(source, point, size), None)
        if item is None or item[0] in samples:
            continue
        offset, row = item
        try:
            length = counter.count(row, verify=True)
        except Exception as exc:
            where = history_location(row.get("history_intervention"), row.get("audios"))
            raise ValueError(f"Native audio check failed at byte {offset}, {where}: {exc}") from exc
        samples[offset] = (row, length)
    if not samples:
        raise ValueError("No JSONL records")
    print(f"[check] {len(samples)} real recordings matched native token IDs and lengths", flush=True)
    ranges = [(i * size // workers, (i + 1) * size // workers) for i in range(workers)]
    history = {"source_lang": Value("string"), "target_lang": Value("string"),
               "masked_turns": [Value("int64")], "recovery_turn": Value("int64")}
    sample_meta = next((row["history_intervention"] for row, _ in samples.values()
                        if row.get("history_intervention") is not None), None)
    aligned = "train_line" in sample_meta if sample_meta is not None else None
    v3 = sample_meta.get("version") == 3 if sample_meta is not None else None
    if aligned is not False:
        history.update(train_line=Value("int64"), timestamp_line=Value("int64"))
    if v3 is not False:
        # Even if all native probes missed sparse interventions, keep every v3 column.
        history.update(version=Value("int64"), mode=Value("string"))
        history.update({key: Value("int64") for key in V3_TOKEN_FIELDS})
    features = Features({"messages": [{"role": Value("string"), "content": Value("string")}],
                         "history_intervention": history,
                         "audios": [Value("string")], "length": Value("int64")})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".fourth-packing-") as work:
        # Exercise the reader in the actual training image before processing millions of rows.
        probe_path = str(Path(work) / "reader-probe")
        probe_rows = [cache_row(row, length) for row, length in samples.values()]
        Dataset.from_list(probe_rows, features=features).save_to_disk(probe_path)
        train, _ = get_cached_dataset(SimpleNamespace(
            cached_dataset=[probe_path], cached_val_dataset=[], data_seed=42,
            dataset_shuffle=False, max_length=max(row["length"] for row in probe_rows)))
        if len(train) != 1 or list(train[0]) != probe_rows:
            raise RuntimeError(f"ms-swift {swift_version} did not read the packing cache as expected")
        checked = check_history_packing(counter, list(train[0]))
        entity = next((r for r in train[0] if has_entities(r)), None)
        if audit and audit["entity_rows"] and entity is None:
            raise ValueError("未读到预检记录的热词样本，请重新运行 check_train_prompt.py")
        if entity is not None:
            other = next((r for r in train[0] if not has_entities(r)), entity)
            _check_history_pair(counter, entity, other)
            print("[热词检查] 训练模板保留了热词，热词未计入答案损失，打包后监督一致", flush=True)
        del train
        print(f"[check] ms-swift {swift_version} cached dataset reader passed", flush=True)
        print(f"[缓存] CPU 进程数 {workers}，全量检查干预标签和恢复轮，"
              f"干预音频{'全部读取' if native_all else '抽样读取'}", flush=True)
        data = Dataset.from_generator(generate_rows, features=features, num_proc=workers, writer_batch_size=128,
                                      cache_dir=str(Path(work) / "work"),
                                      gen_kwargs={"source": str(source), "model": str(model),
                                                  "tokens_json": json.dumps(tokens), "ranges": ranges,
                                                  "verify_intervention_audio": native_all, "aligned": aligned, "v3": v3})
        current_stat = source.stat()
        if (current_stat.st_size, current_stat.st_mtime_ns) != (size, source_stat.st_mtime_ns):
            raise RuntimeError("Source JSONL changed during preprocessing. Use a complete, closed JSONL.")
        column = data.data.column("history_intervention")
        changed = len(data) - column.null_count
        masked = pc.sum(pc.list_value_length(pc.struct_field(column, "masked_turns"))).as_py() or 0
        tagged = (pc.count(pc.struct_field(column, "train_line")).as_py() if "train_line" in history else 0)
        versioned = (pc.count(pc.struct_field(column, "version")).as_py() if "version" in history else 0)
        by_mode = {}
        if versioned:
            if versioned != changed or tagged != changed:
                raise RuntimeError("Mixed versions or missing v3 metadata in intervention cache")
            modes = pc.struct_field(column, "mode")
            for name in V3_TURN_LIMITS:
                matches = pc.equal(modes, name)
                by_mode[name] = pc.sum(matches).as_py() or 0
                if by_mode[name] and name not in checked:
                    first = pc.index(matches, True).as_py()
                    check_history_packing(counter, [data[first], probe_rows[0]])
            validate_v3_totals(changed, masked, by_mode)
            del modes, matches
        elif tagged and (tagged != changed or masked != changed):
            raise RuntimeError("Aligned intervention cache must retain exactly one mask per translated row")
        if stats and changed and (stats.get("alignment_version") == 3 or versioned):
            if (stats.get("alignment_version") != 3 or not versioned or
                    dict.fromkeys(V3_TURN_LIMITS, 0) | stats.get("by_mode", {}) != by_mode):
                raise RuntimeError("v3 intervention modes differ from intervention_stats.json")
        if stats and stats.get("alignment_version") == 2 and tagged != changed:
            raise RuntimeError("Aligned row numbers lost in packing cache")
        if stats and (len(data), changed, masked) != (stats["train_rows"], stats["intervention_rows"],
                                                       stats["masked_turns"]):
            raise RuntimeError("History intervention totals differ from intervention_stats.json")
        if not changed:
            data = data.remove_columns("history_intervention")
        elif not versioned and not checked:
            # Also handle a relocated or hand-built file without the builder's offset sidecar.
            first = pc.index(pc.is_valid(column), True).as_py()
            check_history_packing(counter, [data[first], probe_rows[0]])
        del column, counter
        over = pc.sum(pc.greater(data.data.column("length"), limit)).as_py()
        print(f"[长度统计] 超过 {limit} token 的记录 {over:,} 行，缓存保留全部记录。"
              f"干预 {changed:,} 行，屏蔽 {masked:,} 轮正文。", flush=True)
        if args.shuffle_seed is not None:
            data = data.shuffle(seed=args.shuffle_seed)
        staged = Path(work) / "ready"
        data.save_to_disk(str(staged))
        del data
        saved = load_from_disk(str(staged))
        count = len(saved)
        if audit and count != audit["rows"]:
            raise RuntimeError("缓存行数与预检结果不一致")
        if not count or saved[0]["length"] < 1:
            raise RuntimeError("Could not reopen the exported dataset")
        if changed and len(saved) - saved.data.column("history_intervention").null_count != changed:
            raise RuntimeError("Lost history intervention metadata when saving the packing cache")
        del saved
        shutil.copyfile(token_path, staged / "tokens.txt")
        with (staged / "check.jsonl").open("w", encoding="utf-8") as f:
            for row, _ in list(samples.values())[:2]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (staged / "fourth_cache.json").write_text(json.dumps({
            "format": 4 if versioned else 3 if tagged else 2 if changed else 1,
            **({"by_mode": by_mode} if versioned else {}),
            "source": str(source), "rows": count, "hf_model": str(model),
            "source_size": size, "source_mtime_ns": source_stat.st_mtime_ns,
            "entity_probe_verified": entity is not None,
            "intervention_rows": changed, "masked_turns": masked, "length_limit": limit, "over_limit": over,
            "verified_intervention_rows": changed, "verify_intervention_audio": native_all,
            "tokenizers": version("tokenizers") if changed else None,
            "swift": swift_version, "transformers": version("transformers"), "workers": workers,
            "tokens": tokens, "verified_rows": len(samples), "shuffle_seed": args.shuffle_seed
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        staged.rename(out)
    print(f"[done] {count:,} rows. Use this as the training dataset: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model", type=Path, required=True, help="Matching local Hugging Face model directory")
    parser.add_argument("--output", type=Path, required=True, help="New Hugging Face dataset directory")
    parser.add_argument("--tokens-file", type=Path, help="Defaults to DATASET.tokens.txt")
    parser.add_argument("--workers", type=int, default=32, help="训练前计算样本长度的 CPU 进程数，默认 %(default)s")
    parser.add_argument("--verify-rows", type=int, default=16)
    parser.add_argument("--verify-intervention-audio", action="store_true",
                        help="额外用真实音频逐条检查所有干预行，检查时间更长。默认已全量核对译文 token 及恢复轮监督。")
    parser.add_argument("--max-length", type=int, default=4096, help="Report rows over this training limit, without dropping them")
    parser.add_argument("--shuffle-seed", type=int, help="Shuffle once before packing; default retains source order")
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", ENABLE_AUDIO_OUTPUT="0", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    run(args)


if __name__ == "__main__":
    main()
