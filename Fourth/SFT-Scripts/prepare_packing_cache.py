#!/usr/bin/env python3
"""Build an ms-swift 3.x --cached_dataset from Fourth's recast JSONL, on CPU."""
import argparse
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
from fourth_asr.training_audio import SAMPLE_RATE

AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD = "<|audio_pad|>"


class LengthCounter:
    def __init__(self, template, tokenizer):
        self.template = template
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
            if msg["role"] == "user" and content == "<audio>":
                ref = decode_chunk_ref(audios[len(chunks)])
                samples = round(ref["input_seconds"] * SAMPLE_RATE)
                if samples < max(160, round((ref["end"] - ref["start"]) * SAMPLE_RATE)):
                    raise ValueError("Invalid padded Fourth chunk duration")
                chunks.append(samples)
                content = AUDIO_START + AUDIO_END
            elif any(tag in content for tag in ("<audio>", AUDIO_START, AUDIO_END, AUDIO_PAD)):
                raise ValueError("Unexpected audio marker in Fourth messages")
            messages.append(dict(msg, content=content))
        if len(chunks) != len(audios):
            raise ValueError("Number of audio turns differs from number of references")
        # Use the actual training template for chat wrappers, EOS and all text.
        ids = list(self.template.encode({"messages": messages})["input_ids"])
        starts = [i for i, token in enumerate(ids) if token == self.start]
        if len(starts) != len(chunks) or any(ids[i + 1:i + 2] != [self.end] for i in starts):
            raise ValueError("Training template changed its audio wrapper layout")
        longest = max(chunks)
        counts = [self.audio_token_count(n, longest) for n in chunks]
        length = len(ids) + sum(counts)
        if verify:
            from copy import deepcopy
            native = self.template.encode({"messages": deepcopy(row["messages"]), "audios": list(audios)},
                                          return_length=True)
            expected = []
            offset = 0
            for pos, n in zip(starts, counts):
                expected.extend(ids[offset:pos + 1])
                expected.extend([self.pad] * n)
                offset = pos + 1
            expected.extend(ids[offset:])
            if length != native["length"] or expected != list(native["input_ids"]):
                raise ValueError(f"Fast/native token sequences differ (lengths {length}/{native['length']})")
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


def generate_rows(ranges, source, model, tokens_json):
    counter = load_counter(model, json.loads(tokens_json))
    for start, stop in ranges:
        for offset, row in read_range(source, start, stop):
            try:
                length = counter.count(row)
            except Exception as exc:
                raise ValueError(f"Cannot calculate length at byte {offset}: {exc}") from exc
            # Recast metadata is audit-only. Preserve the training inputs verbatim.
            yield {"messages": row["messages"], "audios": row["audios"], "length": length}


def run(args):
    from datasets import Dataset, Features, Value, load_from_disk
    import multiprocess
    from fourth_asr.sft_checks import read_tokens

    swift_version = version("ms-swift")
    print(f"[prepare] ms-swift={swift_version} | device=cpu | workers={args.workers}", flush=True)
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
    if not size or min(args.workers, args.verify_rows) < 1:
        raise ValueError("Need a nonempty JSONL, at least one worker and at least one verified row")

    # Isolate the CPU workers from thread pools initialized during the native checks.
    multiprocess.set_start_method("spawn", force=True)
    counter = load_counter(str(model), tokens)
    samples = {}
    for i in range(args.verify_rows):
        item = next(read_range(source, i * size // args.verify_rows, size), None)
        if item is None or item[0] in samples:
            continue
        offset, row = item
        try:
            length = counter.count(row, verify=True)
        except Exception as exc:
            raise ValueError(f"Native audio check failed at byte {offset}: {exc}") from exc
        samples[offset] = (row, length)
    if not samples:
        raise ValueError("No JSONL records")
    print(f"[check] {len(samples)} real recordings matched native token IDs and lengths", flush=True)
    del counter
    workers = min(args.workers, size)
    ranges = [(i * size // workers, (i + 1) * size // workers) for i in range(workers)]
    features = Features({"messages": [{"role": Value("string"), "content": Value("string")}],
                         "audios": [Value("string")], "length": Value("int64")})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".fourth-packing-") as work:
        # Exercise the reader in the actual training image before processing millions of rows.
        probe_path = str(Path(work) / "reader-probe")
        probe_rows = [{"messages": row["messages"], "audios": row["audios"], "length": length}
                      for row, length in samples.values()]
        Dataset.from_list(probe_rows, features=features).save_to_disk(probe_path)
        train, _ = get_cached_dataset(SimpleNamespace(
            cached_dataset=[probe_path], cached_val_dataset=[], data_seed=42,
            dataset_shuffle=False, max_length=max(row["length"] for row in probe_rows)))
        if len(train) != 1 or list(train[0]) != probe_rows:
            raise RuntimeError(f"ms-swift {swift_version} did not read the packing cache as expected")
        del train
        print(f"[check] ms-swift {swift_version} cached dataset reader passed", flush=True)
        data = Dataset.from_generator(generate_rows, features=features, num_proc=workers, writer_batch_size=128,
                                      cache_dir=str(Path(work) / "work"),
                                      gen_kwargs={"source": str(source), "model": str(model),
                                                  "tokens_json": json.dumps(tokens), "ranges": ranges})
        current_stat = source.stat()
        if (current_stat.st_size, current_stat.st_mtime_ns) != (size, source_stat.st_mtime_ns):
            raise RuntimeError("Source JSONL changed during preprocessing. Use a complete, closed JSONL.")
        if args.shuffle_seed is not None:
            data = data.shuffle(seed=args.shuffle_seed)
        staged = Path(work) / "ready"
        data.save_to_disk(str(staged))
        del data
        saved = load_from_disk(str(staged))
        count = len(saved)
        if not count or saved[0]["length"] < 1:
            raise RuntimeError("Could not reopen the exported dataset")
        del saved
        shutil.copyfile(token_path, staged / "tokens.txt")
        with (staged / "check.jsonl").open("w", encoding="utf-8") as f:
            for row, _ in list(samples.values())[:2]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (staged / "fourth_cache.json").write_text(json.dumps({
            "format": 1, "source": str(source), "rows": count, "hf_model": str(model),
            "swift": swift_version, "transformers": version("transformers"),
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
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-rows", type=int, default=16)
    parser.add_argument("--shuffle-seed", type=int, help="Shuffle once before packing; default retains source order")
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", ENABLE_AUDIO_OUTPUT="0", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    run(args)


if __name__ == "__main__":
    main()
