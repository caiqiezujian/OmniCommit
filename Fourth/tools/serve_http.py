#!/usr/bin/env python3
"""Serve incremental Fourth ASR to HTTP clients that identify meetings by ID."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fourth_asr.http_logging import DEFAULT_REQUEST_LOG, open_request_log
from fourth_asr.packet_punctuation import (DEFAULT_PACKET_PERIOD_REMOVE_THRESHOLD_MS, DEFAULT_PACKET_PERIOD_THRESHOLD_MS,
                                          resolve_remove_threshold)
from fourth_asr.runtime.stream_cli import add_runtime_arguments, runtime_options
from fourth_asr.service_backend import build_backend, detect_model_protocol
from fourth_asr.service_session import FourthStreamOptions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser, include_legacy_policies=False)
    parser.set_defaults(backend="vllm", number_format="normalized")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18892)
    parser.add_argument("--request-log", type=Path, default=DEFAULT_REQUEST_LOG, metavar="FILE",
                        help="Rotating JSONL request log (default: Fourth/logs/http-requests.jsonl)")
    parser.add_argument("--debug-dir", type=Path, metavar="DIR",
                        help="Directory for per-session meeting logs")
    parser.add_argument("--event-log-mode", choices=("readable", "detailed"), default="readable",
                        help="Write a readable events.jsonl, optionally adding a full model trace in trace.jsonl")
    parser.add_argument("--save-wait-audio", action="store_true",
                        help="Save per-turn WAVs under --debug-dir from the 11th consecutive WAIT until meeting end")
    parser.add_argument("--chunk-ms", type=int, default=1000, help="Model audio step in milliseconds (default: 1000)")
    parser.add_argument("--window-seconds", type=float, default=FourthStreamOptions.window_seconds)
    parser.add_argument("--discard-seconds", type=float, default=FourthStreamOptions.discard_seconds)
    parser.add_argument("--protocol", choices=("auto", "speaker", "plain", "explicit"), default="auto")
    parser.add_argument("--recovery", action=argparse.BooleanOptionalAction, default=False,
                        help="After sustained voiced WAITs, prefill DIRECT on the next audio turn's only decode")
    parser.add_argument("--recovery-wait-turns", type=int, default=FourthStreamOptions.recovery_wait_turns,
                        help="Minimum number of consecutive completed WAIT turns before forcing DIRECT")
    parser.add_argument("--recovery-voiced-seconds", type=float, default=FourthStreamOptions.recovery_voiced_seconds,
                        help="Minimum detected speech in the pending WAIT audio")
    parser.add_argument("--recovery-window-seconds", type=float, default=FourthStreamOptions.recovery_window_seconds,
                        help="Maximum duration of pending audio to group, including the new turn")
    parser.add_argument("--packet-period-to-comma", action=argparse.BooleanOptionalAction, default=False,
                        help="Edit the last committed sentence period once per measured HTTP packet (default off)")
    parser.add_argument("--packet-period-threshold-ms", type=float, default=DEFAULT_PACKET_PERIOD_THRESHOLD_MS,
                        help="Strict upper bound on packet silence for replacing the final period, "
                             "in milliseconds (default: %(default)s)")
    parser.add_argument("--packet-period-remove-threshold-ms", type=float,
                        help=f"Remove a packet-final sentence period in any language below this silence in milliseconds "
                             f"(default {DEFAULT_PACKET_PERIOD_REMOVE_THRESHOLD_MS}, capped at the upper threshold)")
    parser.add_argument("--max-meetings", type=int, default=16,
                        help="Number of meeting histories kept concurrently")
    parser.add_argument("--max-in-flight", type=int, default=8,
                        help="Maximum number of simultaneous meeting operations accepted")
    parser.add_argument("--batch-size", dest="max_batch_size", type=int, default=4,
                        help="Maximum number of meeting decodes active in vLLM at once")
    parser.add_argument("--batch-wait-ms", type=float, default=2.0,
                        help="Maximum time an idle worker waits to group the first arrivals")
    # Accept existing deployment commands; POST now waits for the transcription.
    parser.add_argument("--response-timeout-ms", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--upload-timeout-seconds", type=float, default=10,
                        help="Release the meeting slot if the client stalls while uploading one packet")
    parser.add_argument("--idle-timeout-seconds", type=float, default=600)
    parser.add_argument("--max-packet-seconds", type=float, default=8.0)
    args = parser.parse_args(argv)
    if args.response_timeout_ms is not None:
        print("--response-timeout-ms is obsolete: successful POST requests wait for src.", file=sys.stderr)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if args.backend != "replay" and args.model is None:
        parser.error("--model is required for real inference")
    if min(args.max_meetings, args.max_in_flight, args.max_batch_size) < 1:
        parser.error("meeting, in-flight and batch limits must be positive")
    for name in ("upload_timeout_seconds", "idle_timeout_seconds", "max_packet_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error("--" + name.replace("_", "-") + " must be positive and finite")
    if not math.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
        parser.error("--batch-wait-ms must be nonnegative and finite")
    try:
        args.packet_period_remove_threshold_ms = resolve_remove_threshold(args.packet_period_threshold_ms,
                                                                         args.packet_period_remove_threshold_ms)
        args.chunk_seconds = args.chunk_ms / 1000
        args.max_window_seconds = args.window_seconds
        if args.backend != "replay":
            trained = detect_model_protocol(args.model)
            if args.protocol not in ("auto", trained):
                parser.error(f"Checkpoint uses {trained!r}, incompatible with --protocol {args.protocol}")
            args.protocol = trained
        elif args.protocol == "auto":
            args.protocol = "speaker"
        args.enable_recovery = args.protocol in ("speaker", "explicit") and args.recovery
        options = runtime_options(args, FourthStreamOptions)
        if args.enable_recovery:
            from fourth_asr.recovery import check_recovery_dependencies
            check_recovery_dependencies()
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    from fourth_asr.batch_backend import BatchBackend
    from fourth_asr.http_vllm import HttpVLLMWorker
    from fourth_asr.http_service import create_app
    import uvicorn

    def load_model():
        worker = HttpVLLMWorker if args.backend == "vllm" else BatchBackend
        return worker(lambda: build_backend(args), max_batch_size=args.max_batch_size,
                      batch_wait_ms=args.batch_wait_ms)

    # Meeting histories and one copy of the GPU engine live in this process.
    with open_request_log(args.request_log):
        if args.debug_dir is not None:
            print(f"[http] Meeting logs ({args.event_log_mode}): "
                  f"{args.debug_dir.expanduser().absolute()}/<meeting>/<session>/events.jsonl",
                  file=sys.stderr, flush=True)
        app = create_app(load_model, options, max_meetings=args.max_meetings, max_in_flight=args.max_in_flight,
                         packet_period_to_comma=args.packet_period_to_comma,
                         packet_period_threshold_ms=args.packet_period_threshold_ms,
                         packet_period_remove_threshold_ms=args.packet_period_remove_threshold_ms,
                         idle_timeout_seconds=args.idle_timeout_seconds,
                         max_packet_seconds=args.max_packet_seconds, upload_timeout_seconds=args.upload_timeout_seconds,
                         debug_dir=args.debug_dir, debug_model=str(args.model) if args.model is not None else None,
                         event_log_mode=args.event_log_mode, save_wait_audio=args.save_wait_audio)
        uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
