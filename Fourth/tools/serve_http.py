#!/usr/bin/env python3
"""Serve incremental Fourth ASR to HTTP clients that identify meetings by ID."""
import argparse
from functools import partial
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fourth_asr.http_logging import DEFAULT_REQUEST_LOG, open_request_log
from fourth_asr.live_settings import add_live_arguments, live_app_options, load_live_backend, validate_live_arguments
from fourth_asr.runtime.stream_cli import add_runtime_arguments, runtime_options
from fourth_asr.service_backend import detect_model_protocol
from fourth_asr.service_session import FourthStreamOptions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser, include_legacy_policies=False)
    parser.set_defaults(backend="vllm", number_format="normalized", max_new_tokens=64)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18892)
    add_live_arguments(parser)
    parser.add_argument("--request-log", type=Path, default=DEFAULT_REQUEST_LOG, metavar="FILE",
                        help="Rotating JSONL request log (default: Fourth/logs/http-requests.jsonl)")
    parser.add_argument("--chunk-ms", type=int, default=1000, help="Model audio step in milliseconds (default: 1000)")
    parser.add_argument("--window-seconds", type=float, default=FourthStreamOptions.window_seconds)
    parser.add_argument("--discard-seconds", type=float, default=FourthStreamOptions.discard_seconds)
    parser.add_argument("--protocol", choices=("auto", "speaker", "plain", "explicit"), default="auto")
    parser.add_argument("--max-meetings", type=int, default=16,
                        help="Number of meeting histories kept concurrently")
    parser.add_argument("--max-in-flight", type=int, default=8,
                        help="Maximum number of simultaneous meeting operations accepted")
    # Accept existing deployment commands; POST now waits for the transcription.
    parser.add_argument("--response-timeout-ms", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--upload-timeout-seconds", type=float, default=10,
                        help="Release the meeting slot if the client stalls while uploading one packet")
    parser.add_argument("--idle-timeout-seconds", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--max-packet-seconds", type=float, default=8.0)
    args = parser.parse_args(argv)
    if args.response_timeout_ms is not None:
        print("--response-timeout-ms is obsolete: successful POST requests wait for src.", file=sys.stderr)
    if args.idle_timeout_seconds is not None:
        print("--idle-timeout-seconds is obsolete: meetings stay open during inactivity.", file=sys.stderr)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    validate_live_arguments(parser, args)
    if args.backend != "replay" and args.model is None:
        parser.error("--model is required for real inference")
    if min(args.max_meetings, args.max_in_flight) < 1:
        parser.error("meeting and in-flight limits must be positive")
    for name in ("upload_timeout_seconds", "max_packet_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error("--" + name.replace("_", "-") + " must be positive and finite")
    try:
        args.chunk_seconds = args.chunk_ms / 1000
        args.max_window_seconds = args.window_seconds
        if args.backend != "replay":
            trained = detect_model_protocol(args.model)
            if args.protocol not in ("auto", trained):
                parser.error(f"Checkpoint uses {trained!r}, incompatible with --protocol {args.protocol}")
            args.protocol = trained
        elif args.protocol == "auto":
            args.protocol = "speaker"
        args.enable_recovery = args.protocol in ("speaker", "explicit") and args.enable_recovery
        options = runtime_options(args, FourthStreamOptions)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    from fourth_asr.http_service import create_app
    import uvicorn

    # Meeting histories and one copy of the GPU engine live in this process.
    with open_request_log(args.request_log):
        if args.debug_dir is not None:
            print(f"[http] Meeting logs ({args.event_log_mode}): "
                  f"{args.debug_dir.expanduser().absolute()}/<meeting>/<session>/events.jsonl",
                  file=sys.stderr, flush=True)
        app = create_app(partial(load_live_backend, args), options, max_meetings=args.max_meetings, max_in_flight=args.max_in_flight,
                         **live_app_options(args),
                         max_packet_seconds=args.max_packet_seconds, upload_timeout_seconds=args.upload_timeout_seconds,
                         debug_dir=args.debug_dir, debug_model=str(args.model) if args.model is not None else None,
                         event_log_mode=args.event_log_mode, save_wait_audio=args.save_wait_audio)
        uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
