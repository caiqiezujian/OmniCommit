#!/usr/bin/env python3
"""Start the OmniCommit streaming ASR Web service."""
from functools import partial
from copy import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnicommit_asr.service_backend import build_backend, detect_model_protocol, validate_manifest
from omnicommit_asr.service_web import create_app, serve_web
from omnicommit_asr.web_settings import parse_web_settings


def load_model(args):
    """Called during Web lifespan startup, once per process, never per session."""
    if args.decode_policy == "single_pass":
        from omnicommit_asr.runtime.stream_cli import build_backend as load_single_pass
        capacity = copy(args)
        if args.context_policy == "window":
            # Reserve for the shortest possible step and longest possible audio item.
            capacity.chunk_seconds = min(args.chunk_seconds, 1.)
        factory = None
        if args.backend == "vllm" and (args.web_log_dir is not None or args.token_logprobs):
            from omnicommit_asr.web_tokens import WebVLLMBackend
            factory = partial(WebVLLMBackend, token_logprobs=args.token_logprobs or None)
        return load_single_pass(capacity, manifest_validator=validate_manifest, vllm_factory=factory,
                                max_audio_item_seconds=args.max_chunk_ms / 1000)
    if args.backend == "vllm":
        from omnicommit_asr.http_vllm import HttpVLLMWorker
        from omnicommit_asr.runtime.vllm_backend import create_async_engine

        engine_factory = partial(create_async_engine, collect_request_metrics=True)
        worker = HttpVLLMWorker(partial(build_backend, args, engine_factory=engine_factory),
                                max_batch_size=args.max_batch_size, batch_wait_ms=args.batch_wait_ms,
                                forced_max_new_tokens=min(args.max_new_tokens, args.forced_max_new_tokens),
                                repeat_early_stop_count=args.repeat_early_stop_count)
        # Preserve the Web /health flag using the initialized engine's resolved setting.
        worker.mm_processor_cache_gb = getattr(worker._backend, "mm_processor_cache_gb", 0)
        return worker
    from omnicommit_asr.batch_backend import BatchBackend
    return BatchBackend(partial(build_backend, args), max_batch_size=args.max_batch_size,
                        batch_wait_ms=args.batch_wait_ms)


def main(argv=None):
    parser, args, options = parse_web_settings(argv, protocol_detector=detect_model_protocol)
    app = partial(create_app, max_window_seconds=args.max_window_seconds,
                  decode_policy=args.decode_policy, packet_seconds=args.packet_seconds)
    if args.decode_policy == "http":
        app = partial(app, speaker_delay_enabled=args.speaker_delay,
                      repetition_turns=args.repetition_turns,
                      repeat_early_stop_count=args.repeat_early_stop_count,
                      max_packet_seconds=args.max_packet_seconds)
    else:
        app = partial(app, max_chunk_ms=args.max_chunk_ms, web_log_dir=args.web_log_dir,
                      save_audio=args.save_audio, model_path=args.model,
                      token_logprobs=args.token_logprobs if args.backend == "vllm" else 0)
    serve_web(parser, args, partial(load_model, args), options, app)


if __name__ == "__main__":
    main()
