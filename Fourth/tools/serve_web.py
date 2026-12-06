#!/usr/bin/env python3
"""Start the Fourth streaming ASR Web service."""
from functools import partial
from pathlib import Path
import sys

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))

from fourth_asr.live_settings import live_app_options, load_live_backend
from fourth_asr.service_backend import detect_model_protocol
from fourth_asr.service_web import create_app, serve_web
from fourth_asr.web_eval_settings import parse_web_settings


def main(argv=None):
    parser, args, options = parse_web_settings(argv, protocol_detector=detect_model_protocol)
    speaker_factory = None
    if args.nemotron_model_dir is not None:
        from fourth_asr.nemotron_runner import NemotronRunner
        speaker_factory = partial(NemotronRunner, args.nemotron_model_dir.expanduser().resolve(),
                                  python=args.nemotron_python, device=args.nemotron_device,
                                  cuda_visible_devices=args.nemotron_cuda_visible_devices)
    serve_web(parser, args, partial(load_live_backend, args), options,
              partial(create_app, max_window_seconds=args.max_window_seconds,
                      **live_app_options(args), nemotron_runner_factory=speaker_factory,
                      debug_dir=args.debug_dir, debug_model=str(args.model) if args.model is not None else None,
                      event_log_mode=args.event_log_mode, save_wait_audio=args.save_wait_audio,
                      silero_vad_model=args.silero_vad_model, silero_quiet_threshold=args.silero_quiet_threshold))


if __name__ == "__main__":
    main()
