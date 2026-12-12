"""Configure the OmniCommit Web service."""
from __future__ import annotations

import argparse
import math

from .runtime.stream_cli import add_runtime_arguments, runtime_options
from .service_backend import detect_model_protocol
from .service_session import ASRStreamOptions
from .service_web import add_web_arguments


def parse_web_settings(argv=None, *, protocol_detector=detect_model_protocol):
    parser = argparse.ArgumentParser(description="Start the OmniCommit streaming ASR Web service.")
    add_runtime_arguments(parser)
    add_web_arguments(parser)
    parser.add_argument("--chunk-ms", type=int, default=1000, help="Audio step used during SFT")
    parser.add_argument("--window-seconds", type=float, help="Default live audio window, including the new chunk (60 s)")
    parser.add_argument("--discard-seconds", type=float, help="Oldest live audio to discard on overflow (50 s)")
    parser.add_argument("--max-window-seconds", type=float,
                        help="Largest selectable window; vLLM reserves audio slots for at least 120 s by default")
    parser.add_argument("--protocol", choices=["auto", "speaker", "explicit", "plain"], default="auto",
                        help="Auto-detect the trained action format from the merged checkpoint")
    parser.set_defaults(backend="vllm", port=18891, number_format="normalized")
    args = parser.parse_args(argv)
    args.chunk_seconds = args.chunk_ms / 1000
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
        if args.context_policy == "window":
            if args.max_window_seconds is None and args.backend == "vllm":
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
        options = runtime_options(args, ASRStreamOptions)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    return parser, args, options
