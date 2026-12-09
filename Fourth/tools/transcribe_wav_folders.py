#!/usr/bin/env python3
"""按一级文件夹批量转录 WAV，保存识别结果和每条音频的完整逐轮事件。直接运行本文件。"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.batch_backend import BatchBackend
from fourth_asr.runtime.streaming import GenerationTruncated
from fourth_asr.service_session import FourthStreamOptions
from fourth_asr.web_eval_settings import WebEvalSettings, parse_web_settings
from fourth_asr.web_file_transcription import iter_web_file_turns


# 在 GPU 服务器上改这里，然后 python Fourth/tools/transcribe_wav_folders.py。
INPUT_ROOT = Path("/data/yb/Code/OmniCommit/datasets/folder_eval/test")
OUTPUT_ROOT = INPUT_ROOT.parent / "output"
EVENTS_ROOT = INPUT_ROOT.parent / "events"
MODEL = Path("/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721")
GPU_IDS = "0"                # 如 "0,1"：同一个 vLLM 模型使用两卡张量并行。
BATCH_SIZE = 4               # 每个引擎的总并发 WAV 数。设为 1 可逐文件运行。
CHUNK_MS = 1000
WINDOW_SECONDS = 60
DISCARD_SECONDS = 50
MAX_CONTEXT_TOKENS = 4352
MAX_NEW_TOKENS = 512
GPU_MEMORY_UTILIZATION = 0.85
TAIL_SILENCE_SECONDS = 2.0 if hasattr(FourthStreamOptions, "tail_silence_seconds") else 0.0
ENABLE_RECOVERY = False      # 与 Fourth 离线文件评测的默认设置相同。
RECOVERY_WAIT_TURNS = 5
SILERO_VAD_MODEL = None      # 如需启用，填本地 silero_vad.onnx 路径。
FFMPEG = "ffmpeg"


def make_settings():
    devices = [d.strip() for d in GPU_IDS.split(",")]
    if not all(devices) or len(set(devices)) != len(devices):
        raise ValueError("GPU_IDS 需填写互不重复的 GPU 编号")
    args = ["--backend", "vllm", "--model", str(MODEL), "--protocol", "speaker",
            "--chunk-ms", str(CHUNK_MS), "--window-seconds", str(WINDOW_SECONDS),
            "--discard-seconds", str(DISCARD_SECONDS), "--max-context-tokens", str(MAX_CONTEXT_TOKENS),
            "--max-new-tokens", str(MAX_NEW_TOKENS), "--tensor-parallel-size", str(len(devices)),
            "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
            "--recovery-wait-turns", str(RECOVERY_WAIT_TURNS),
            "--recovery" if ENABLE_RECOVERY else "--no-recovery"]
    if TAIL_SILENCE_SECONDS:
        args.extend(["--tail-silence-seconds", str(TAIL_SILENCE_SECONDS)])
    if SILERO_VAD_MODEL is not None:
        args.extend(["--silero-vad-model", str(SILERO_VAD_MODEL)])
    _, parsed, options = parse_web_settings(args)
    return WebEvalSettings(parsed, options, ",".join(devices), FFMPEG)


def write_line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


class LoggedBackend:
    """Observe backend replies before the normal Fourth parser; retain at most one turn's calls."""
    def __init__(self, backend):
        self.backend = backend
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def generate(self, messages, audios):
        return self._call(self.backend.generate, messages, audios)

    def generate_with_prefix(self, messages, audios, prefix):
        return self._call(self.backend.generate_with_prefix, messages, audios, prefix)

    def _call(self, generate, messages, audios, *prefix):
        call = {"call": len(self.calls) + 1, "prefix": prefix[0] if prefix else "",
                "audio_samples": [len(wav) for wav in audios]}
        started = time.perf_counter()
        try:
            reply = generate(messages, audios, *prefix)
        except Exception as exc:
            call.update(type="model_error", error=str(exc), error_type=type(exc).__name__)
            if isinstance(exc, GenerationTruncated):
                call.update(raw_text=exc.candidate_text, **exc.as_dict())
            raise
        else:
            fields = reply.copy() if isinstance(reply, dict) else {"text": reply}
            call.update(type="model_reply", raw_text=fields.pop("text"), **fields)
            return reply
        finally:
            call["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
            self.calls.append(call)


def transcribe_one(path, event_file, backend, settings):
    started = time.perf_counter()
    model = LoggedBackend(backend)
    trace = {}
    pieces = []
    turns = gaps = directs = 0
    paragraph_break = False
    result = {"audio": str(path), "text": "", "events": str(event_file)}
    with event_file.open("w", encoding="utf-8") as events:
        write_line(events, {"type": "start", "audio": str(path), "model": str(settings.model_path),
                            "chunk_seconds": settings.options.chunk_seconds,
                            "window_seconds": settings.options.window_seconds,
                            "tail_silence_seconds": getattr(settings.options, "tail_silence_seconds", 0.),
                            "enable_recovery": settings.options.enable_recovery})

        def save_calls(turn, event):
            for call in model.calls:
                write_line(events, {"turn": turn, "event": event, **call})
            model.calls.clear()

        detector = settings.new_silence_detector()
        with closing(iter_web_file_turns(path, model, settings.options, ffmpeg=settings.ffmpeg,
                                         trace=trace, silence_detector=detector)) as stream:
            while True:
                try:
                    row = next(stream)
                except StopIteration:
                    break
                except Exception as exc:
                    save_calls(trace.get("turn"), trace.get("event"))
                    result.update(status="partial_error" if pieces else "error", error=str(exc))
                    write_line(events, {"type": "error", "stage": trace.get("stage"), "turn": trace.get("turn"),
                                        "event": trace.get("event"), "source_start_seconds": trace.get("source_start_seconds"),
                                        "source_end_seconds": trace.get("source_end_seconds"),
                                        "error_type": type(exc).__name__, "error": str(exc)})
                    break
                save_calls(row["turn"], row["event"])
                write_line(events, row)  # Entire Fourth result, including WAIT, tail and EOF.
                turns += 1
                if row.get("truncation", {}).get("status") == "gap":
                    gaps += 1
                    paragraph_break = True
                if row["action"] == "DIRECT":
                    directs += 1
                    for part in row["transcript_parts"]:
                        if pieces and (paragraph_break or part["speaker_change"]):
                            pieces.append("\n")
                        pieces.append(part["text"])
                        paragraph_break = False
        result["text"] = "".join(pieces)
        if "status" not in result:
            if gaps:
                result["status"] = "partial_gap" if result["text"].strip() else "decode_gap"
            elif result["text"].strip():
                result["status"] = "ok"
            else:
                result["status"] = "all_wait" if not directs else "empty_transcript"
        write_line(events, {"type": "finish", "status": result["status"], "turns": turns,
                            "gap_turns": gaps, "elapsed_seconds": time.perf_counter() - started})
    return result


def file_jobs(folder, wavs, events_root):
    # On Linux "clip.wav" and "clip.WAV" can coexist. Reserve the ordinary stem paths first.
    directory = events_root / folder.name
    reserved = {directory / (wav.stem + ".jsonl") for wav in wavs}
    used = set()
    for wav in wavs:
        target = directory / (wav.stem + ".jsonl")
        if target in used:
            target = directory / (wav.name + ".jsonl")
            suffix = 0
            while target in reserved or target in used:
                suffix += 1
                target = directory / f"{wav.name}.{suffix}.jsonl"
        used.add(target)
        yield wav, target


def run(input_root, output_root, events_root, settings, *, batch_size):
    root, output, events = (Path(p).resolve() for p in (input_root, output_root, events_root))
    if not root.is_dir():
        raise NotADirectoryError(root)
    if len({root, output, events}) != 3 or batch_size < 1:
        raise ValueError("输入、结果和事件应是不同目录，batch_size 至少为 1")
    if not shutil.which(settings.ffmpeg):
        raise FileNotFoundError(f"找不到 FFmpeg: {settings.ffmpeg}")
    groups = {}
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and folder.resolve() not in (output, events):
            groups[folder] = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".wav" and p.is_file())
    total = sum(map(len, groups.values()))
    print(f"[Fourth] {len(groups)} 个子目录，{total} 条 WAV，最大批量 {batch_size}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    events.mkdir(parents=True, exist_ok=True)
    failed = done = 0
    with ExitStack() as resources:
        if total:
            settings.args.max_batch_size = batch_size
            backend = resources.enter_context(closing(BatchBackend(settings.make_backend, max_batch_size=batch_size)))
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=batch_size))
        for folder in groups:
            (events / folder.name).mkdir(exist_ok=True)
            (output / (folder.name + ".jsonl")).write_text("", encoding="utf-8")
        jobs = (job for folder, wavs in groups.items() for job in file_jobs(folder, wavs, events))
        pending = {}
        while True:
            while len(pending) < batch_size:
                job = next(jobs, None)
                if job is None:
                    break
                wav, log = job
                pending[pool.submit(transcribe_one, wav, log, backend, settings)] = wav
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                wav = pending.pop(future)
                record = future.result()
                with (output / (wav.parent.name + ".jsonl")).open("a", encoding="utf-8") as out:
                    write_line(out, record)
                done += 1
                failed += record["status"] not in ("ok", "all_wait")
                print(f"[{done}/{total}] {wav.parent.name}/{wav.name} {record['status']}", flush=True)
        if total:
            print(f"[vLLM] 实际最大批量 {backend.stats()['largest_batch']}", flush=True)
    print(f"[完成] {done} 条，有错误或缺口 {failed} 条。结果 {output}，事件 {events}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(int(bool(run(INPUT_ROOT, OUTPUT_ROOT, EVENTS_ROOT, make_settings(), batch_size=BATCH_SIZE))))
