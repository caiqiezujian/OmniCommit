"""Raw model scoring for the independent WAV/VID evaluators."""
import math
from pathlib import Path
import re

import numpy as np
import soundfile as sf

from .protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol
from .runtime.inference_backend import multimodal_messages
from .runtime.streaming import GenerationTruncated
from .runtime.vllm_backend import VLLMBackend
from .service_backend import detect_model_protocol
from .service_session import FourthStreamSession


MODEL = Path("/data/yb/Code/OmniCommit/models/fourth-speaker-full-merged")
GPU_IDS = "0"
BATCH_SIZE = 4
CHUNK_MS = 1000
WINDOW_SECONDS = 60
DISCARD_SECONDS = 50
MAX_CONTEXT_TOKENS = 4352
MAX_NEW_TOKENS = 512
GPU_MEMORY_UTILIZATION = .85
RATE = 16000


# These spellings are interpreted as media slots or chat boundaries when a
# previous assistant reply is rendered again. Quote them only in prompt history.
CHAT_OR_MEDIA_MARKER = re.compile(
    r"<audio>|<\|(?:im_start|im_end|endoftext|(?:audio|image|vision|video)_(?:pad|start|end))\|>"
)


class ManifestVLLMBackend(VLLMBackend):
    """Expose the tokens vLLM produced, including a length-capped completion."""

    def _run_requests(self, requests):
        try:
            return super()._run_requests(requests)
        except Exception as exc:
            raise RuntimeError(f"vLLM.generate(batch={len(requests)}): {type(exc).__name__}: {exc}") from exc

    def _decode_reply(self, output, expected):
        try:
            reply = super()._decode_reply(output, expected)
        except GenerationTruncated as cutoff:
            # The engine returned these tokens. Keep the whole capped hypothesis
            # for scoring, including any repetition the model actually produced.
            ids = output.outputs[0].token_ids
            reply = {
                "text": self.tokenizer.decode(ids, skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False),
                "finish_reason": "length", "prompt_tokens": cutoff.prompt_tokens,
                "num_cached_tokens": getattr(output, "num_cached_tokens", None),
            }
        # Read on the engine's owner thread, before another group is dispatched.
        reply["request_batch_size"] = getattr(self, "last_batch_size", None)
        completion = output.outputs[0]
        reply.update(finish_reason=completion.finish_reason, stop_reason=getattr(completion, "stop_reason", None),
                     generated_tokens=len(completion.token_ids))
        return reply


def transcript_body(reply):
    text = reply.replace(DIRECT, "").replace(WAIT, "").replace(SPK_CHANGE, "")
    return text if text.strip() else ""


class ManifestStreamSession(FourthStreamSession):
    """Score each generated turn while retaining the model's reply for the next chunk."""

    def _model_reply(self, reply, end_of_audio):
        if not isinstance(reply, str):
            raise TypeError("推理后端没有返回文本字符串")
        text = transcript_body(reply)
        history_reply = CHAT_OR_MEDIA_MARKER.sub(lambda match: "&lt;" + match[0][1:], reply)
        # The action tracks whether any text was committed. An empty DIRECT
        # still appears as the model's original DIRECT in the next prompt.
        return {"text": history_reply, "display_text": text, "segments": [],
                "action": "DIRECT" if text else "WAIT"}

    def _decode_turn(self, history, pcm, end_of_audio):
        generated, parsed = self._generate_turn(history, pcm, end_of_audio)
        if isinstance(generated, dict):
            parsed["raw_reply"] = generated["text"]
            for key in ("request_batch_size", "finish_reason", "stop_reason", "generated_tokens"):
                if key in generated:
                    parsed[key] = generated[key]
        else:
            parsed["raw_reply"] = generated
        return generated, parsed, history


def show_first_prompt(tokenizer, model_path=MODEL):
    system = get_protocol("speaker").system_prompt("normalized")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "<audio>"}]
    rendered = tokenizer.apply_chat_template(multimodal_messages(messages), tokenize=False,
                                             add_generation_prompt=True)
    print(f"[ASR prompt] model={model_path}\n{rendered}", flush=True)
    if system not in rendered:
        raise ValueError(f"导出目录的 chat template 丢失了 Fourth system 提示词: {model_path}")


def load_model(model_path=MODEL, *, gpu_ids=GPU_IDS, batch_size=BATCH_SIZE,
               chunk_ms=CHUNK_MS, window_seconds=WINDOW_SECONDS):
    if detect_model_protocol(model_path) != "speaker":
        raise ValueError(f"需要带 DIRECT/WAIT/SPK_CHANGE 的 Fourth 合并 HF 模型: {model_path}")
    model = ManifestVLLMBackend(
        model_path, dtype="bfloat16", tensor_parallel_size=len(gpu_ids.split(",")),
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION, max_batch_size=batch_size,
        max_context_tokens=MAX_CONTEXT_TOKENS, max_new_tokens=MAX_NEW_TOKENS,
        max_audio_turns=math.ceil(window_seconds * 1000 / chunk_ms),
        max_audio_seconds=max(.5, chunk_ms / 1000), enable_prefix_caching=True,
    )
    show_first_prompt(model.tokenizer, model_path)
    return model


def record_turn(trace, event):
    raw = event["raw_reply"]
    trace["completed_turns"] += 1
    trace["wait_replies"] += int(raw.strip() == WAIT)
    trace["empty_direct_replies"] += int(DIRECT in raw and not event["display_text"])
    trace["emitted_chars"] += len(event["display_text"])
    size = event.get("request_batch_size")
    if size:
        trace["largest_request_batch"] = max(size, trace.get("largest_request_batch", 0))
    trace["last_replies"].append({
        "turn": event["turn"], "event": event["event"], "end_seconds": event["end_seconds"], "raw": raw[:200],
        "request_batch_size": size, "finish_reason": event.get("finish_reason"),
        "stop_reason": event.get("stop_reason"), "generated_tokens": event.get("generated_tokens"),
        "prompt_tokens": event.get("prompt_tokens"), "num_cached_tokens": event.get("num_cached_tokens"),
    })
    del trace["last_replies"][:-4]


def decode_pass(path, backend, options, chunk_ms, *, trace=None):
    session = ManifestStreamSession(backend, options)
    pieces = []

    def append_turn(audio=None, *, final_chunk=False, end_of_audio=False):
        kind = "end_of_audio" if end_of_audio else "audio"
        if trace is not None:
            trace.update(stage="decode", event=kind, turn=session.turn_count + 1,
                         start_seconds=session.heard_seconds)
            if audio is not None:
                trace["peak_abs"] = max(trace.get("peak_abs", 0.), float(np.max(np.abs(audio))))
        try:
            event = session.step(audio, final_chunk=final_chunk, end_of_audio=end_of_audio)
        except Exception as exc:
            raise RuntimeError(f"{kind} turn={session.turn_count + 1}: {exc}") from exc
        pieces.append(event["display_text"])
        if trace is not None:
            record_turn(trace, event)
        if event.get("finish_reason") == "length":
            print(f"[LENGTH] {path.name} {event['event']} turn={event['turn']} 已保留本轮生成的正文", flush=True)

    with sf.SoundFile(path) as wav:
        frames, sr = len(wav), wav.samplerate
        if trace is not None:
            trace.update(stage="read_wav", duration_seconds=frames / sr, sample_rate=sr, channels=wav.channels)
        if not frames:
            raise ValueError("空 WAV")
        divisor = math.gcd(sr, RATE)
        pos = turn = 0
        while pos < frames:
            turn += 1
            if trace is not None:
                trace.update(stage="read_wav", event="audio", turn=turn, start_seconds=pos / sr)
            # 从录音起点计算边界，避免各源采样率下的累计舍入误差。
            end = min(frames, round(turn * chunk_ms * sr / 1000))
            block = wav.read(end - pos, dtype="float32", always_2d=True)
            if not len(block) or len(block) != end - pos or not np.isfinite(block).all():
                raise ValueError(f"音频读取异常，起始采样点 {pos}")
            mono = block.mean(axis=1)
            if sr != RATE:
                from scipy.signal import resample_poly

                mono = resample_poly(mono, RATE // divisor, sr // divisor)
                count = max(1, min(round(chunk_ms * RATE / 1000),
                                   round(end * RATE / sr) - round(pos * RATE / sr)))
                mono = mono[:count]
                if len(mono) < count:
                    mono = np.pad(mono, (0, count - len(mono)))
            append_turn(np.clip(mono, -1, 1), final_chunk=end == frames)
            pos = end
    append_turn(end_of_audio=True)
    return "".join(pieces)
