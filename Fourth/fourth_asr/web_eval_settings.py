"""Resolve Fourth web launch settings for the HTTP UI and local file evaluation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import shutil
import subprocess

from .runtime.stream_cli import add_runtime_arguments, runtime_options
from .service_backend import build_backend, detect_model_protocol
from .service_session import FourthStreamOptions
from .service_web import add_web_arguments


DEFAULT_WEB_CONFIG = Path(__file__).resolve().parents[1] / "web_config.sh"


def parse_web_settings(argv=None, *, path_base=None, protocol_detector=detect_model_protocol):
    parser = argparse.ArgumentParser(description="Start the Fourth streaming ASR Web service.")
    add_runtime_arguments(parser)
    add_web_arguments(parser)
    parser.add_argument("--silero-vad-model", type=Path, metavar="ONNX",
                        help="Gate sustained silence before decoding using a local streaming Silero ONNX on CPU")
    parser.add_argument("--silero-quiet-threshold", type=float, default=.10,
                        help="Only frames at or below this speech probability qualify as quiet (default 0.10)")
    parser.add_argument("--chunk-ms", type=int, default=1000, help="Audio step used during SFT")
    parser.add_argument("--window-seconds", type=float, help="Default live audio window, including the new chunk (60 s)")
    parser.add_argument("--discard-seconds", type=float, help="Oldest live audio to discard on overflow (50 s)")
    parser.add_argument("--max-window-seconds", type=float,
                        help="Largest selectable window; vLLM reserves audio slots for at least 120 s by default")
    parser.add_argument("--protocol", choices=["auto", "speaker", "explicit", "plain"], default="auto",
                        help="Auto-detect the trained action format from the merged checkpoint")
    parser.add_argument("--recovery", dest="enable_recovery", action=argparse.BooleanOptionalAction,
                        default=FourthStreamOptions.enable_recovery,
                        help="After sustained voiced WAITs, prefill DIRECT on the next audio turn's only decode")
    parser.add_argument("--recovery-wait-turns", type=int, default=FourthStreamOptions.recovery_wait_turns,
                        help="Minimum number of consecutive completed WAIT turns before forcing DIRECT")
    parser.add_argument("--recovery-voiced-seconds", type=float, default=FourthStreamOptions.recovery_voiced_seconds,
                        help="Minimum detected speech in the pending WAIT audio")
    parser.add_argument("--recovery-overlap-seconds", type=float, default=.8)
    parser.add_argument("--recovery-window-seconds", type=float, default=FourthStreamOptions.recovery_window_seconds,
                        help="Maximum duration of pending audio to group, including the new turn")
    parser.set_defaults(backend="vllm", port=18891, number_format="normalized")
    args = parser.parse_args(argv)
    if path_base is not None:
        # start_server.sh runs from Fourth; a separate evaluation can run from any directory.
        for name in ("model", "silero_vad_model", "replies"):
            path = getattr(args, name)
            if path is not None and not path.is_absolute():
                setattr(args, name, path_base / path)
    if not 0 <= args.silero_quiet_threshold < .5:
        parser.error("--silero-quiet-threshold must be in [0, 0.5)")
    args.chunk_seconds = args.chunk_ms / 1000
    if args.model is None and args.backend != "replay":
        parser.error("--model is required for HF and vLLM inference")
    try:
        if args.context_policy != "window" and any(value is not None for value in
                (args.window_seconds, args.discard_seconds, args.max_window_seconds)):
            parser.error("Window settings require --context-policy window")
        if args.window_seconds is None:
            args.window_seconds = FourthStreamOptions.window_seconds
        if args.discard_seconds is None:
            args.discard_seconds = FourthStreamOptions.discard_seconds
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
        args.enable_recovery = args.protocol in ("speaker", "explicit") and args.enable_recovery
        options = runtime_options(args, FourthStreamOptions)
        if args.enable_recovery:
            from fourth_asr.recovery import check_recovery_dependencies
            check_recovery_dependencies()
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    return parser, args, options


# WEB_ARGS is a Bash array. Sourcing the config preserves substitutions, quotes,
# and empty arguments exactly as start_server.sh passes them to serve_web.py.
_READ_CONFIG = r"""
set -euo pipefail
source "./$1" >&2
if [[ -n "${SILERO_VAD_MODEL:-}" ]]; then
    WEB_ARGS+=(--silero-vad-model "$SILERO_VAD_MODEL" --silero-quiet-threshold "$SILERO_QUIET_THRESHOLD")
fi
ffmpeg_path=$(type -P ffmpeg || :)
if [[ -n "$ffmpeg_path" && -n "${MSYSTEM:-}" ]]; then
    ffmpeg_path=$(cygpath -am "$ffmpeg_path")
fi
printf '%s\0' "${CUDA_VISIBLE_DEVICES+x}" "${CUDA_VISIBLE_DEVICES-}" "$ffmpeg_path" \
    --model "$ASR_MODEL" "${WEB_ARGS[@]}"
"""


def _bash():
    if os.name == "nt" and (git := shutil.which("git")):
        # The Windows system bash.exe may target a WSL distro with different paths.
        git_bash = Path(git).resolve().parents[1] / "bin" / "bash.exe"
        if git_bash.is_file():
            return str(git_bash)
    return "bash"


@dataclass
class WebEvalSettings:
    args: argparse.Namespace
    options: FourthStreamOptions
    gpu_ids: str | None
    ffmpeg: str
    _vad_model: object = field(init=False, default=None, repr=False)

    @property
    def model_path(self):
        return self.args.model

    def make_backend(self):
        # vLLM reads the visible devices while initializing its worker.
        if self.gpu_ids is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.gpu_ids
        self._load_vad_model()
        return build_backend(self.args)

    def _load_vad_model(self):
        if self._vad_model is None and self.args.silero_vad_model is not None:
            from .silero_vad import SileroVadModel

            self._vad_model = SileroVadModel(self.args.silero_vad_model,
                                             quiet_threshold=self.args.silero_quiet_threshold)
        return self._vad_model

    def new_silence_detector(self):
        model = self._load_vad_model()
        return model.new_stream() if model is not None else None


def load_web_settings(config_path=DEFAULT_WEB_CONFIG, *, model_path=None, gpu_ids=None, disable_recovery=False):
    """Read the web launcher configuration without starting a server or loading model weights."""
    config = Path(config_path).resolve(strict=True)
    result = subprocess.run([_bash(), "-c", _READ_CONFIG, "read-web-config", config.name],
                            cwd=config.parent, stdout=subprocess.PIPE, check=True)
    fields = result.stdout.split(b"\0")
    if fields[-1] or len(fields) < 6:
        raise ValueError(f"Invalid web configuration output from {config}")
    has_gpu, configured_gpu, ffmpeg, *argv = (os.fsdecode(item) for item in fields[:-1])
    if model_path is not None:
        argv.extend(["--model", str(Path(model_path).resolve())])
    if disable_recovery:
        # File evaluation disables recovery before runtime dependency checks.
        argv.append("--no-recovery")
    _, args, options = parse_web_settings(argv, path_base=config.parent)
    if args.silero_vad_model is not None and not args.silero_vad_model.is_file():
        raise FileNotFoundError(f"Silero model configured by {config} is missing: {args.silero_vad_model}")
    if gpu_ids is None and has_gpu:
        gpu_ids = configured_gpu
    return WebEvalSettings(args, options, gpu_ids, ffmpeg or "ffmpeg")
