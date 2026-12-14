"""Configure the OmniCommit Web service."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from .http_output_guard import DEFAULT_REPEAT_EARLY_STOP_COUNT
from .http_repetition import DEFAULT_REPETITION_TURNS
from .runtime.stream_cli import add_runtime_arguments, runtime_options
from .runtime.streaming import chunk_milliseconds
from .service_backend import detect_model_protocol
from .service_session import ASRStreamOptions
from .service_web import add_web_arguments


def _add_http_arguments(parser):
    group = parser.add_argument_group("HTTP decoding in the Web service")
    group.add_argument("--speaker-delay", action=argparse.BooleanOptionalAction, default=True)
    group.add_argument("--recovery", action=argparse.BooleanOptionalAction, default=True)
    group.add_argument("--recovery-wait-seconds", type=float, default=5.0)
    group.add_argument("--repetition-turns", type=int, default=DEFAULT_REPETITION_TURNS)
    group.add_argument("--repeat-early-stop-count", type=int, default=DEFAULT_REPEAT_EARLY_STOP_COUNT)
    group.add_argument("--forced-max-new-tokens", type=int, default=64)
    group.add_argument("--batch-size", dest="max_batch_size", type=int, default=4)
    group.add_argument("--batch-wait-ms", type=float, default=2.0, help="Synchronous backends only")
    group.add_argument("--max-packet-seconds", type=float, default=8.0)
    parser.set_defaults(max_new_tokens=64)


def _validate_http_arguments(parser, args):
    if not 1 <= args.max_packet_seconds <= 8:
        parser.error("--max-packet-seconds must be in [1, 8]")
    if not 1000 <= args.chunk_ms <= chunk_milliseconds(args.max_packet_seconds):
        parser.error("--chunk-ms must be at least 1000 and fit within --max-packet-seconds")
    if args.packet_seconds > args.window_seconds:
        parser.error("--chunk-ms must fit within --window-seconds")
    if not 0 < args.recovery_wait_seconds <= 8:
        parser.error("--recovery-wait-seconds must be in (0, 8]")
    if args.repetition_turns < 2:
        parser.error("--repetition-turns must be at least 2")
    if args.repeat_early_stop_count < 0 or args.repeat_early_stop_count == 1:
        parser.error("--repeat-early-stop-count must be 0 or at least 2")
    if args.max_new_tokens < 1 or args.forced_max_new_tokens < 1:
        parser.error("--max-new-tokens and --forced-max-new-tokens must be positive")
    if args.max_batch_size < 1 or not math.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
        parser.error("--batch-size must be positive and --batch-wait-ms finite and nonnegative")


def parse_web_settings(argv=None, *, protocol_detector=detect_model_protocol):
    # Only an explicit opt-in enables the HTTP policies and AsyncLLM worker.
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--decode-policy", choices=("single_pass", "http"), default="single_pass",
                          help="Use --decode-policy http --help to see HTTP decoding options")
    profile, _ = selector.parse_known_args(argv)
    http = profile.decode_policy == "http"
    parser = argparse.ArgumentParser(description="Start the OmniCommit streaming ASR Web service.",
                                     parents=[selector])
    add_runtime_arguments(parser, include_legacy_policies=not http)
    add_web_arguments(parser)
    if http:
        _add_http_arguments(parser)
    else:
        group = parser.add_argument_group("Single-pass Web experiments")
        group.add_argument("--max-chunk-ms", type=int, default=8000, help="Largest selectable Web chunk (1000–8000)")
        group.add_argument("--web-log-dir", type=Path, help="One private diagnostics directory per Web session")
        group.add_argument("--save-audio", action=argparse.BooleanOptionalAction, default=False,
                           help="Save each Web input as WAV alongside diagnostics (off by default)")
        group.add_argument("--token-logprobs", type=int, default=0,
                           help="vLLM generated-token top K, 0 disables probability collection")
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=not http,
                        help="Force eager execution instead of allowing vLLM to use CUDA graphs")
    parser.add_argument("--chunk-ms", type=int, default=1000, help="Default Web audio packet length in milliseconds")
    parser.add_argument("--window-seconds", type=float, help="Default live audio window, including the new chunk (60 s)")
    parser.add_argument("--discard-seconds", type=float, help="Oldest live audio to discard on overflow (50 s)")
    parser.add_argument("--max-window-seconds", type=float,
                        help="Largest selectable window. HTTP mode defaults to --window-seconds.")
    parser.add_argument("--protocol", choices=["auto", "speaker", "explicit", "plain"], default="auto",
                        help="Auto-detect the trained action format from the merged checkpoint")
    parser.set_defaults(backend="vllm", port=18891, number_format="normalized")
    args = parser.parse_args(argv)
    args.packet_seconds = args.chunk_ms / 1000
    # Like serve_http, reserve one history slot per second even for larger packets.
    args.chunk_seconds = 1.0 if http else args.packet_seconds
    if args.max_sessions < 1:
        parser.error("--max-sessions must be positive")
    if args.model is None and args.backend != "replay":
        parser.error("--model is required for HF and vLLM inference")
    try:
        if args.context_policy != "window" and any(value is not None for value in
                (args.window_seconds, args.discard_seconds, args.max_window_seconds)):
            parser.error("Window settings require --context-policy window")
        if args.window_seconds is None:
            args.window_seconds = ASRStreamOptions.window_seconds
        if args.discard_seconds is None:
            args.discard_seconds = ASRStreamOptions.discard_seconds
        if http:
            _validate_http_arguments(parser, args)
        else:
            if not 1000 <= args.max_chunk_ms <= 8000 or args.chunk_ms > args.max_chunk_ms:
                parser.error("--max-chunk-ms must be in [1000, 8000] and cover --chunk-ms")
            if not 0 <= args.token_logprobs <= 20:
                parser.error("--token-logprobs must be in [0, 20]")
            if args.save_audio and args.web_log_dir is None:
                parser.error("--save-audio requires --web-log-dir")
            # Preserve the fixed cadence of legacy sub-second or non-window CLI runs.
            if args.chunk_ms < 1000 or args.context_policy != "window":
                args.max_chunk_ms = args.chunk_ms
        if args.context_policy == "window":
            if args.max_window_seconds is None and http:
                args.max_window_seconds = args.window_seconds
            elif args.max_window_seconds is None and args.backend == "vllm":
                args.max_window_seconds = max(120.0, args.window_seconds)
            if args.max_window_seconds is not None and (not math.isfinite(args.max_window_seconds)
                    or args.max_window_seconds < args.window_seconds):
                parser.error("--max-window-seconds must be finite and at least --window-seconds")
        if args.backend != "replay":
            trained = protocol_detector(args.model)
            if args.protocol not in ("auto", trained):
                parser.error(f"Checkpoint uses {trained!r}, incompatible with --protocol {args.protocol}")
            args.protocol = trained
        elif args.protocol == "auto":
            args.protocol = "speaker"
        if http:
            args.enable_recovery = args.protocol in ("speaker", "explicit") and args.recovery
        options = runtime_options(args, ASRStreamOptions)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    return parser, args, options
