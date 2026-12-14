"""Inspect the original synchronous vLLM completion for a Web single-pass turn."""
import logging
import math
import time

from .runtime.vllm_backend import VLLMBackend


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _native_timings(metrics):
    # V1 timestamps share a monotonic clock. Offline engines may omit all stats.
    timings = {}
    for name, first, last in (("queue", "queued_ts", "scheduled_ts"),
                              ("prefill", "scheduled_ts", "first_token_ts"),
                              ("decode", "first_token_ts", "last_token_ts")):
        start, end = getattr(metrics, first, None), getattr(metrics, last, None)
        if _finite(start) and _finite(end) and 0 < start <= end:
            timings[name] = round((end - start) * 1000, 3)
    return timings


def _piece(tokenizer, token_id):
    # A byte-level BPE token may contain only part of a Unicode character.
    # Keep the vocabulary spelling in that case. Only the full decode is ASR text.
    try:
        text = tokenizer.decode([token_id], skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
        if isinstance(text, str) and "\ufffd" not in text:
            return text
    except Exception:
        pass
    try:
        piece = tokenizer.convert_ids_to_tokens(token_id)
        if isinstance(piece, str):
            return piece
    except Exception:
        pass
    return None


def _tokens(tokenizer, token_ids, logprobs, top_k):
    pieces = {}

    def piece(key):
        if key not in pieces:
            pieces[key] = _piece(tokenizer, key)
        return pieces[key]

    rows = []
    for i, token_id in enumerate(token_ids):
        row = {"id": token_id, "text": piece(token_id)}
        rows.append(row)
        if top_k is None or not hasattr(logprobs, "__len__") or i >= len(logprobs):
            continue
        scores = logprobs[i]
        if not isinstance(scores, dict):
            continue
        sampled = scores.get(token_id)
        score = getattr(sampled, "logprob", None)
        rank = getattr(sampled, "rank", None)
        if _finite(score):
            row["logprob"] = score
        if type(rank) is int:
            row["rank"] = rank
        # vLLM may also include the sampled token outside its top-k.
        candidates = [(key, lp.logprob) for key, lp in scores.items()
                      if _finite(getattr(lp, "logprob", None))]
        candidates.sort(key=lambda item: item[1], reverse=True)
        if candidates and top_k:
            row["top"] = [{"id": key, "text": piece(key), "logprob": value}
                          for key, value in candidates[:top_k]]
    return rows


class WebVLLMBackend(VLLMBackend):
    """Opt-in Web diagnostics. No state from one completion survives into the next."""

    def __init__(self, model_path, *, token_logprobs=None, **kwargs):
        if token_logprobs is not None and (type(token_logprobs) is not int or not 0 <= token_logprobs <= 20):
            raise ValueError("token_logprobs must be between 0 and 20")
        super().__init__(model_path, **kwargs)
        self.token_logprobs = token_logprobs
        if token_logprobs is not None:
            self.sampling = self.sampling.clone()
            self.sampling.logprobs = token_logprobs

    def _generate(self, messages, audios, prefix):
        # Keep VLLMBackend's prepare/run/decode sequence, timing the same calls.
        started = time.perf_counter()
        request, expected = self._prepare_request(messages, audios, prefix)
        prepared = time.perf_counter()
        output, = self._run_requests([request])
        finished = time.perf_counter()
        timings = {"prepare": round((prepared - started) * 1000, 3),
                   "generate": round((finished - prepared) * 1000, 3)}
        try:
            reply = self._decode_reply(output, expected)
        except Exception as exc:
            exc.decode_trace = self._trace(output, timings)
            raise
        reply["decode_trace"] = self._trace(output, timings)
        return reply

    def _trace(self, output, timings):
        trace = {"max_new_tokens": self.max_new_tokens, "max_context_tokens": self.max_context_tokens,
                 "timings_ms": timings}
        try:
            timings.update(_native_timings(getattr(output, "metrics", None)))
            prompt = getattr(output, "prompt_token_ids", None)
            cached = getattr(output, "num_cached_tokens", None)
            trace["prompt_tokens"] = len(prompt) if prompt is not None else None
            trace["num_cached_tokens"] = cached if type(cached) is int else None
            if len(output.outputs) != 1:
                return trace
            completion = output.outputs[0]
            ids = completion.token_ids
            reason = getattr(completion, "stop_reason", None)
            trace.update(generated_tokens=len(ids), finish_reason=completion.finish_reason,
                         stop_reason=reason if isinstance(reason, (str, int)) else None)
            raw = getattr(completion, "text", None)
            if isinstance(raw, str):
                trace["raw_text"] = raw
            cumulative = getattr(completion, "cumulative_logprob", None)
            if _finite(cumulative):
                trace["cumulative_logprob"] = cumulative
            trace["tokens"] = _tokens(self.tokenizer, ids, getattr(completion, "logprobs", None),
                                      self.token_logprobs)
            if not isinstance(raw, str) or (not raw and ids):
                decoded = self.tokenizer.decode(list(ids), skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
                if isinstance(decoded, str):
                    trace["raw_text"] = decoded
        except Exception:
            # Preserve the reply or the original exception even for incomplete diagnostics.
            logging.getLogger(__name__).exception("Could not capture complete Web token details")
        return trace
