"""Persistent local MOSS worker with optional raw model replies for the Web journal."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading

import numpy as np


WORKER = Path(__file__).resolve().parents[1] / "tools" / "moss_worker.py"
SAMPLE_RATE = 16000


class MossRunner:
    def __init__(self, model_path, python=sys.executable, *, device="cpu",
                 cuda_visible_devices=None, timeout_seconds=300, include_raw=False):
        self.model_path = Path(model_path).expanduser().resolve()
        self.python = python
        self.device = device
        self.cuda_visible_devices = cuda_visible_devices
        self.include_raw = include_raw
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("MOSS timeout must be positive and finite")
        self.timeout_seconds = timeout_seconds
        self._closed = False
        self._process = None
        self._serial = threading.Lock()
        self._lifecycle = threading.Lock()

    def _get_worker(self):
        with self._lifecycle:
            if self._closed:
                raise RuntimeError("MOSS runner is closed")
            if self._process is None:
                env = os.environ.copy()
                # Resolve packages in the selected interpreter, even when Fourth
                # runs in a different virtualenv/PYTHONPATH.
                env.pop("PYTHONPATH", None)
                env["HF_HUB_OFFLINE"] = "1"
                if self.cuda_visible_devices is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(self.cuda_visible_devices)
                command = [self.python, "-u", str(WORKER), str(self.model_path), self.device]
                if self.include_raw:
                    command.append("--include-raw")
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            return self._process

    def _stop(self, process):
        with self._lifecycle:
            if process is not None and self._process is process:
                self._process = None
                process.kill()
                process.wait()
                process.stdin.close()
                process.stdout.close()

    def _request(self, data):
        with self._serial:
            process = self._get_worker()
            timed_out = threading.Event()

            def expire():
                timed_out.set()
                self._stop(process)

            timer = threading.Timer(self.timeout_seconds, expire)
            timer.daemon = True
            timer.start()
            try:
                process.stdin.write(struct.pack("<I", len(data)))
                process.stdin.write(data)
                process.stdin.flush()
                line = process.stdout.readline(1024 * 1024)
                if not line.endswith(b"\n"):
                    raise RuntimeError("MOSS worker exited or sent an incomplete response; see server stderr")
                result = json.loads(line)
            except Exception as error:
                self._stop(process)
                if timed_out.is_set():
                    raise TimeoutError("MOSS worker timed out") from error
                raise
            finally:
                timer.cancel()
                timer.join()
            if "error" in result:
                # Valid response from a live model. A bad inference should not
                # evict the checkpoint and force the next meeting to reload it.
                raise RuntimeError(result["error"])
            return result

    def prepare(self):
        """Load the actual checkpoint once in the selected interpreter."""
        return self._request(b"")["runtime"]

    def __call__(self, pcm):
        return self.with_diagnostics(pcm)["segments"]

    def with_diagnostics(self, pcm):
        samples = np.ascontiguousarray(pcm, dtype="<f4")
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
            raise ValueError("MOSS expects finite, mono 16 kHz PCM")
        return self._request(memoryview(samples).cast("B"))

    def close(self):
        with self._lifecycle:
            self._closed = True
            process = self._process
        self._stop(process)
