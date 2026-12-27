"""Offline Qwen text segmentation. The caller assigns the worker's GPUs."""
from __future__ import annotations

import json
import os
from pathlib import Path


def _check_model(model: Path, tp: int):
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    heads = text.get("num_attention_heads")
    kv = text.get("num_key_value_heads")
    if isinstance(heads, int) and heads % tp:
        raise ValueError(f"attention heads={heads} incompatible with TP={tp}")
    # A smaller set of KV heads may be replicated across TP workers.
    if isinstance(kv, int) and kv > 0 and max(kv, tp) % min(kv, tp):
        raise ValueError(f"KV heads={kv} incompatible with TP={tp}")


def _failure(error, attempts, raw=""):
    return dict(error=str(error)[:512] or "invalid Qwen response", attempts=attempts, raw=raw[:4096])


class Generator:
    """Return one validated cuts record or a bounded failure per input job.

    Only actual model submissions count as attempts. Loading and engine errors
    propagate so a failed worker cannot mark an entire shard as bad input.
    """

    def __init__(self, model: str, tp: int, batch_size: int, max_model_len: int = 8192,
                 gpu_memory: float = 0.90, retries: int = 2, queue_size: int | None = None):
        if tp < 1 or batch_size < 1 or max_model_len <= 32 or retries < 0 or not 0 < gpu_memory <= 1:
            raise ValueError("invalid TP, batch size, context length, retries or GPU memory fraction")
        self.model = Path(model).expanduser()
        self.tp, self.batch_size = tp, batch_size
        # Let vLLM refill freed slots before the longest generation finishes.
        # This does not increase the engine's max_num_seqs or KV budget.
        self.queue_size = max(batch_size, queue_size or batch_size)
        self.max_model_len, self.gpu_memory, self.retries = max_model_len, gpu_memory, retries
        self._llm = None

    def _load(self):
        _check_model(self.model, self.tp)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                          VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=str(self.model), tokenizer=str(self.model), trust_remote_code=False,
            dtype="bfloat16", tensor_parallel_size=self.tp, distributed_executor_backend="mp",
            gpu_memory_utilization=self.gpu_memory, max_model_len=self.max_model_len,
            max_num_seqs=min(512, self.batch_size), max_num_batched_tokens=32768,
            enable_prefix_caching=True, enable_chunked_prefill=True, enforce_eager=False,
            limit_mm_per_prompt={"image": 0, "video": 0}, seed=42,
        )
        self._tokenizer = llm.get_tokenizer()
        self._sampling = SamplingParams
        self._llm = llm

    def _tokens(self, chat):
        ids = self._tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids, = ids
        if not ids:
            raise RuntimeError("Qwen chat template produced no tokens")
        return ids

    def _batch(self, jobs, indices, results, rounds):
        from bc_realign.resegment_prompt import messages
        from bc_realign.resegment_response import checked_cuts

        prompts, params, submitted = [], [], []
        for i in indices:
            previous = results[i]
            rnd = rounds[i]
            try:
                reason = previous.get("error", "")
                chat = messages(jobs[i], retry=reason)
                blocks = [[b["text"]] for b in jobs[i]["blocks"]]
                source = json.dumps(blocks, ensure_ascii=False, separators=(",", ":"))
            except (ValueError, KeyError, TypeError) as exc:
                results[i] = _failure(exc, previous.get("attempts", 0), previous.get("raw", ""))
                continue
            # Reserve room for the JSON copy including escaping and block
            # delimiters. Shorten only the few-shot examples using actual token
            # counts, never the recording, hard boundaries or terminology.
            size = len(self._tokenizer.encode(source, add_special_tokens=False))
            budget = max(128, int(size * 2.1) + 144 if rnd else int(size * 1.85) + 96)
            ids, level = self._tokens(chat), "full"
            if len(chat) > 2 and len(ids) + budget > self.max_model_len:
                for candidate in ("short", "minimal", "bare"):
                    shorter = self._tokens(messages(jobs[i], retry=reason, level=candidate))
                    if len(shorter) < len(ids):
                        ids, level = shorter, candidate
                    if len(ids) + budget <= self.max_model_len:
                        break
            left = self.max_model_len - len(ids)
            if left < max(32, size):
                error = f"insufficient Qwen context: prompt={len(ids)}, limit={self.max_model_len}"
                results[i] = _failure(error, previous.get("attempts", 0), previous.get("raw", ""))
                continue
            prompts.append({"prompt_token_ids": ids})
            params.append(self._sampling(
                temperature=0.20 if rnd else 0.0, top_p=0.95 if rnd else 1.0,
                max_tokens=min(left, budget), repetition_penalty=1.0,
                seed=42 + rnd, skip_special_tokens=True,
            ))
            submitted.append((i, level, size))
        if not submitted:
            return []
        if len(submitted) > self.batch_size:
            # Run likely long decodes first, then scatter results to input order.
            order = sorted(range(len(submitted)), key=lambda k: -submitted[k][2])
            prompts = [prompts[k] for k in order]
            params = [params[k] for k in order]
            submitted = [submitted[k] for k in order]
        replies = self._llm.generate(prompts, sampling_params=params, use_tqdm=False)
        if len(replies) != len(submitted):
            raise RuntimeError(f"vLLM returned {len(replies)} responses for {len(submitted)} requests")

        invalid = []
        for (i, level, _), reply in zip(submitted, replies):
            attempts = results[i].get("attempts", 0) + 1
            completion = reply.outputs[0] if reply.outputs else None
            raw = completion.text if completion else ""
            try:
                if not completion:
                    raise ValueError("empty Qwen response")
                if completion.finish_reason == "length":
                    raise ValueError("Qwen response reached token limit")
                if completion.finish_reason != "stop":
                    raise RuntimeError(f"vLLM generation failed: {completion.finish_reason}")
                cuts, regrouped = checked_cuts(jobs[i], raw)
                results[i] = dict(cuts=cuts, attempts=attempts)
                if regrouped:
                    results[i]["regrouped"] = True
            except ValueError as exc:
                results[i] = _failure(exc, attempts, raw)
                invalid.append(i)
            if level != "full":
                results[i]["prompt_level"] = level
        return invalid

    def generate(self, jobs: list[dict], *, reasons=None, rounds=None) -> list[dict]:
        """With saved round indices, run one pass and persist only genuine retries as pending."""
        if not jobs:
            return []
        if self._llm is None:
            self._load()
        results = [{} for _ in jobs] if reasons is None else [dict(error=r) for r in reasons]
        deferred = rounds is not None
        rounds = list(rounds) if deferred else [0] * len(jobs)
        if (len(results) != len(jobs) or len(rounds) != len(jobs)
                or any(type(r) is not int or not 0 <= r <= self.retries for r in rounds)):
            raise ValueError("invalid retry state for Qwen requests")
        pending = list(range(len(jobs)))
        while pending:
            invalid = []
            for start in range(0, len(pending), self.queue_size):
                indices = pending[start:start + self.queue_size]
                invalid.extend(self._batch(jobs, indices, results, rounds))
            pending = [i for i in invalid if rounds[i] < self.retries]
            for i in pending:
                rounds[i] += 1
                if deferred:
                    results[i].update(pending=True, retry_round=rounds[i])
            if deferred:
                break
        return results
