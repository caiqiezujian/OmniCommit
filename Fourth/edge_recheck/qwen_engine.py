"""Offline text review in one GPU group. GPU selection is the caller's job."""

from __future__ import annotations

from bc_realign.resegment_vllm import Generator as OfflineQwen
from bc_realign.resegment_vllm import _failure

OUTPUT_TOKENS = 512


class Generator(OfflineQwen):
    """Reuse the segmentation worker's lazy engine, tokenizer and retry queue."""

    def _batch(self, jobs, indices, results, rounds):
        from .qwen_prompt import messages, parse

        prompts, params, submitted = [], [], []
        for i in indices:
            prior = results[i]
            try:
                chat = messages(jobs[i], retry=prior.get("error", ""))
            except ValueError as exc:
                results[i] = _failure(
                    exc, prior.get("attempts", 0), prior.get("raw", "")
                )
                continue
            # Count the formatted prompt, including demonstrations and retry
            # feedback. Never trim one side of a pair just to fit the context.
            ids = self._tokens(chat)
            if len(ids) + OUTPUT_TOKENS > self.max_model_len:
                error = f"复核上下文不足，输入 {len(ids)}，预留 {OUTPUT_TOKENS}，上限 {self.max_model_len}"
                results[i] = _failure(
                    error, prior.get("attempts", 0), prior.get("raw", "")
                )
                continue
            rnd = rounds[i]
            prompts.append({"prompt_token_ids": ids})
            params.append(
                self._sampling(
                    temperature=0.2 if rnd else 0.0,
                    top_p=0.95 if rnd else 1.0,
                    seed=42 + rnd,
                    max_tokens=OUTPUT_TOKENS,
                    skip_special_tokens=True,
                )
            )
            submitted.append(i)
        if not submitted:
            return []

        replies = self._llm.generate(prompts, sampling_params=params, use_tqdm=False)
        if len(replies) != len(submitted):
            raise RuntimeError(f"vLLM 返回 {len(replies)} 条，应有 {len(submitted)} 条")

        invalid = []
        for i, reply in zip(submitted, replies):
            attempts = results[i].get("attempts", 0) + 1
            if len(reply.outputs) != 1:
                raise RuntimeError(
                    f"vLLM 每条应返回一个结果，实际 {len(reply.outputs)} 个"
                )
            answer = reply.outputs[0]
            raw = answer.text or ""
            if answer.finish_reason == "length":
                results[i] = _failure(
                    "复核输出达到长度上限，已拒绝截断的回答", attempts, raw
                )
                continue
            if answer.finish_reason != "stop":
                raise RuntimeError(f"vLLM 生成异常结束，原因 {answer.finish_reason}")
            try:
                verdict = parse(jobs[i], raw)
            except ValueError as exc:
                results[i] = _failure(exc, attempts, raw)
                invalid.append(i)
            else:
                results[i] = {"verdict": verdict, "attempts": attempts}
        return invalid
