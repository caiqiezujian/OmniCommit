#!/usr/bin/env python3
"""Serve incremental Fourth ASR to HTTP clients that identify meetings by ID."""
import argparse
from functools import partial
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fourth_asr.http_logging import DEFAULT_REQUEST_LOG, open_request_log
from fourth_asr.http_output_guard import DEFAULT_REPEAT_EARLY_STOP_COUNT
from fourth_asr.runtime.stream_cli import add_runtime_arguments, runtime_options
from fourth_asr.http_repetition import DEFAULT_REPETITION_TURNS
from fourth_asr.service_backend import build_backend, detect_model_protocol
from fourth_asr.service_session import FourthStreamOptions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser, include_legacy_policies=False)
    parser.set_defaults(backend="vllm", number_format="normalized", max_new_tokens=64)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18892)
    parser.add_argument("--request-log", type=Path, default=DEFAULT_REQUEST_LOG, metavar="FILE",
                        help="Rotating JSONL request log (default: Fourth/logs/http-requests.jsonl)")
    parser.add_argument("--debug-dir", type=Path, metavar="DIR",
                        help="Root for session logs and automatic audio capture when a WAIT review is triggered")
    parser.add_argument("--event-log-mode", choices=("readable", "detailed"), default="readable",
                        help="Write a readable events.jsonl, optionally adding a full model trace in trace.jsonl")
    parser.add_argument("--save-wait-audio", action="store_true",
                        help="Save per-turn WAVs under --debug-dir from the 11th consecutive WAIT until meeting end")
    parser.add_argument("--chunk-ms", type=int, default=1000, help="Model audio step in milliseconds (default: 1000)")
    parser.add_argument("--window-seconds", type=float, default=FourthStreamOptions.window_seconds)
    parser.add_argument("--discard-seconds", type=float, default=FourthStreamOptions.discard_seconds)
    parser.add_argument("--protocol", choices=("auto", "speaker", "plain", "explicit"), default="auto")
    parser.add_argument("--speaker-delay", action=argparse.BooleanOptionalAction, default=True,
                        help="Hold new speakers and decode accumulated audio at release. "
                             "An accepted merged turn feeds the next decode. HTTP src includes speaker change markers with the new speaker's text.")
    parser.add_argument("--speaker-delay-turns", type=int, default=2,
                        help="Audio turns to hold starting with the switch turn; another switch releases the earlier span")
    parser.add_argument("--recovery", action=argparse.BooleanOptionalAction, default=False,
                        help="Review recent audio on the turn that reaches the consecutive WAIT threshold")
    parser.add_argument("--recovery-wait-turns", type=int, default=FourthStreamOptions.recovery_wait_turns,
                        help="Number of consecutive natural WAITs that triggers a same-turn unforced review")
    parser.add_argument("--recovery-mode", choices=("merged_audio", "per_turn"), default=FourthStreamOptions.recovery_mode,
                        help="Slide one joined waveform until it yields text (merged_audio), "
                             "or review the individual audio/WAIT turns (per_turn)")
    parser.add_argument("--max-meetings", type=int, default=16,
                        help="Number of meeting histories kept concurrently")
    parser.add_argument("--max-in-flight", type=int, default=8,
                        help="Maximum number of simultaneous meeting operations accepted")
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
    if args.repetition_turns < 2:
        parser.error("--repetition-turns must be at least 2")
    if args.speaker_delay_turns < 1:
        parser.error("--speaker-delay-turns must be at least 1")
    if args.max_new_tokens < 1 or args.forced_max_new_tokens < 1:
        parser.error("--max-new-tokens and --forced-max-new-tokens must be positive")
    if args.repeat_early_stop_count < 0 or args.repeat_early_stop_count == 1:
        parser.error("--repeat-early-stop-count must be 0 or at least 2")
    if args.backend != "replay" and args.model is None:
        parser.error("--model is required for real inference")
    if min(args.max_meetings, args.max_in_flight, args.max_batch_size) < 1:
        parser.error("meeting, in-flight and batch limits must be positive")
    for name in ("upload_timeout_seconds", "max_packet_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error("--" + name.replace("_", "-") + " must be positive and finite")
    if not math.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
        parser.error("--batch-wait-ms must be nonnegative and finite")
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
        args.enable_recovery = args.protocol in ("speaker", "explicit") and args.recovery
        options = runtime_options(args, FourthStreamOptions)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    from fourth_asr.batch_backend import BatchBackend
    from fourth_asr.http_vllm import HttpVLLMWorker
    from fourth_asr.http_service import create_app
    import uvicorn

    def load_model():
        if args.backend == "vllm":
            from fourth_asr.runtime.vllm_backend import create_async_engine
            engine_factory = partial(create_async_engine, collect_request_metrics=args.debug_dir is not None)
            return HttpVLLMWorker(lambda: build_backend(args, engine_factory=engine_factory),
                                  max_batch_size=args.max_batch_size, batch_wait_ms=args.batch_wait_ms,
                                  forced_max_new_tokens=min(args.max_new_tokens, args.forced_max_new_tokens),
                                  repeat_early_stop_count=args.repeat_early_stop_count)
        return BatchBackend(lambda: build_backend(args), max_batch_size=args.max_batch_size,
                            batch_wait_ms=args.batch_wait_ms)

    # Meeting histories and one copy of the GPU engine live in this process.
    with open_request_log(args.request_log):
        if args.debug_dir is not None:
            print(f"[http] Meeting logs ({args.event_log_mode}): "
                  f"{args.debug_dir.expanduser().absolute()}/<meeting>/<session>/events.jsonl",
                  file=sys.stderr, flush=True)
        app = create_app(load_model, options, max_meetings=args.max_meetings, max_in_flight=args.max_in_flight,
                         repetition_turns=args.repetition_turns,
                         speaker_delay_enabled=args.speaker_delay, speaker_delay_turns=args.speaker_delay_turns,
                         repeat_early_stop_count=args.repeat_early_stop_count,
                         max_packet_seconds=args.max_packet_seconds, upload_timeout_seconds=args.upload_timeout_seconds,
                         debug_dir=args.debug_dir, debug_model=str(args.model) if args.model is not None else None,
                         event_log_mode=args.event_log_mode, save_wait_audio=args.save_wait_audio)
        uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
