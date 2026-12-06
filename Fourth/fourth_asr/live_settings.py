"""Common decoding, scheduling and optional diarization settings for both live services."""
import argparse
from functools import partial
import math
from pathlib import Path
import sys

from .http_output_guard import DEFAULT_REPEAT_EARLY_STOP_COUNT
from .http_repetition import DEFAULT_REPETITION_TURNS
from .service_backend import build_backend
from .service_session import FourthStreamOptions


def add_live_arguments(parser):
    parser.add_argument("--moss-model-dir", type=Path, help="Local MOSS-Transcribe-Diarize checkpoint for the optional speaker timeline")
    parser.add_argument("--moss-python", default=sys.executable, help="Python executable in the MOSS environment")
    parser.add_argument("--moss-device", default="cpu", help="Torch device for the MOSS worker, e.g. cpu or cuda:0")
    parser.add_argument("--moss-cuda-visible-devices", help="Override CUDA_VISIBLE_DEVICES in the MOSS worker only")
    parser.add_argument("--debug-dir", type=Path, metavar="DIR",
                        help="Directory for per-session debug logs")
    parser.add_argument("--event-log-mode", choices=("readable", "detailed"), default="readable",
                        help="Write a readable events.jsonl, optionally adding a full model trace in trace.jsonl")
    parser.add_argument("--save-wait-audio", action="store_true",
                        help="Enable WAIT-triggered per-turn WAV capture under --debug-dir")
    parser.add_argument("--speaker-delay", action=argparse.BooleanOptionalAction, default=True,
                        help="Hold new speakers and decode accumulated audio at release. "
                             "An accepted merged turn feeds the next decode. Clients receive plain transcript text.")
    parser.add_argument("--speaker-delay-turns", type=int, default=2,
                        help="Audio turns to hold starting with the switch turn; another switch releases the earlier span")
    parser.add_argument("--recovery", dest="enable_recovery", action=argparse.BooleanOptionalAction, default=False,
                        help="Review the recent audio at the WAIT threshold, once until new text")
    parser.add_argument("--recovery-wait-turns", type=int, default=FourthStreamOptions.recovery_wait_turns,
                        help="Number of consecutive natural WAITs that triggers a same-turn unforced review")
    parser.add_argument("--recovery-mode", choices=("merged_audio", "per_turn"), default=FourthStreamOptions.recovery_mode,
                        help="Review one joined waveform and continue from its reply (merged_audio), "
                             "or review the individual audio/WAIT turns (per_turn)")
    parser.add_argument("--repetition-turns", type=int, default=DEFAULT_REPETITION_TURNS,
                        help="Retry after this many nonempty turns repeat one phrase (minimum 2; WAITs do not count)")
    parser.add_argument("--forced-max-new-tokens", type=int, default=64,
                        help="vLLM token budget per forced DIRECT, capped by --max-new-tokens (default: %(default)s)")
    parser.add_argument("--repeat-early-stop-count", type=int, default=DEFAULT_REPEAT_EARLY_STOP_COUNT,
                        help="Suppress a repeating tail after this many copies; vLLM also stops during generation "
                             "(0 off; default: %(default)s)")
    parser.add_argument("--batch-size", dest="max_batch_size", type=int, default=4,
                        help="Maximum number of meeting decodes active in vLLM at once")
    parser.add_argument("--batch-wait-ms", type=float, default=2.0,
                        help="Initial grouping delay for synchronous backends. vLLM schedules arrivals directly.")


def validate_live_arguments(parser, args):
    if args.repetition_turns < 2:
        parser.error("--repetition-turns must be at least 2")
    if args.speaker_delay_turns < 1:
        parser.error("--speaker-delay-turns must be at least 1")
    if args.max_new_tokens < 1 or args.forced_max_new_tokens < 1:
        parser.error("--max-new-tokens and --forced-max-new-tokens must be positive")
    if args.repeat_early_stop_count < 0 or args.repeat_early_stop_count == 1:
        parser.error("--repeat-early-stop-count must be 0 or at least 2")
    if args.max_batch_size < 1:
        parser.error("--batch-size must be positive")
    if not math.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
        parser.error("--batch-wait-ms must be nonnegative and finite")


def load_live_backend(args):
    from .batch_backend import BatchBackend
    from .http_vllm import HttpVLLMWorker

    if args.backend == "vllm":
        from .runtime.vllm_backend import create_async_engine
        engine_factory = partial(create_async_engine, collect_request_metrics=getattr(args, "debug_dir", None) is not None)
        return HttpVLLMWorker(lambda: build_backend(args, engine_factory=engine_factory),
                              max_batch_size=args.max_batch_size, batch_wait_ms=args.batch_wait_ms,
                              forced_max_new_tokens=min(args.max_new_tokens, args.forced_max_new_tokens),
                              repeat_early_stop_count=args.repeat_early_stop_count)
    return BatchBackend(lambda: build_backend(args), max_batch_size=args.max_batch_size,
                        batch_wait_ms=args.batch_wait_ms)


def delivery_options(args):
    return dict(repetition_turns=args.repetition_turns, speaker_delay_enabled=args.speaker_delay,
                speaker_delay_turns=args.speaker_delay_turns, repeat_early_stop_count=args.repeat_early_stop_count)


def live_app_options(args, *, moss_raw_diagnostics=False):
    moss_factory = None
    if args.moss_model_dir is not None:
        from .moss_runner import MossRunner
        moss_factory = partial(MossRunner, args.moss_model_dir.expanduser().resolve(), python=args.moss_python,
                               device=args.moss_device, cuda_visible_devices=args.moss_cuda_visible_devices,
                               include_raw=moss_raw_diagnostics)
    return dict(moss_runner_factory=moss_factory, **delivery_options(args))
