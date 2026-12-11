#!/usr/bin/env python3
"""Start the OmniCommit streaming ASR Web service."""
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omnicommit_asr.service_backend import build_backend, detect_model_protocol
from omnicommit_asr.service_web import create_app, serve_web
from omnicommit_asr.web_settings import parse_web_settings


def main(argv=None):
    parser, args, options = parse_web_settings(argv, protocol_detector=detect_model_protocol)
    serve_web(parser, args, lambda: build_backend(args), options,
              partial(create_app, max_window_seconds=args.max_window_seconds,
                      audio_prompt_reminder=args.audio_prompt_reminder,
                      silero_vad_model=args.silero_vad_model, silero_quiet_threshold=args.silero_quiet_threshold))


if __name__ == "__main__":
    main()
