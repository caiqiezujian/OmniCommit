"""JSONL client for the isolated, stateful Nemotron speaker worker."""
import base64
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np


WORKER = Path(__file__).resolve().parents[1] / "tools" / "nemotron_worker.py"


class NemotronRunner:
    def __init__(self, model_path, python=None, *, device="cuda:0", cuda_visible_devices=None,
                 timeout_seconds=300):
        self.model_path = Path(model_path).expanduser().resolve()
        self.python = python or sys.executable
        self.device = device
        self.cuda_visible_devices = cuda_visible_devices
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Expected positive Nemotron worker timeout")
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._serial = threading.Lock()
        self._child = None
        self._closed = False

    def _process(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Nemotron runner is closed")
            if self._child is None:
                env = os.environ.copy()
                env.pop("PYTHONPATH", None)
                env["HF_HUB_OFFLINE"] = "1"
                if self.cuda_visible_devices is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(self.cuda_visible_devices)
                self._child = subprocess.Popen(
                    [self.python, "-u", str(WORKER), str(self.model_path), self.device],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return self._child

    def _kill(self, child):
        # Kill before closing buffered pipes: a reader can be blocked on their lock.
        with self._lock:
            if self._child is not child or child is None:
                return
            self._child = None
            child.kill()
            child.wait()
            child.stdin.close()
            child.stdout.close()

    def _request(self, op, **fields):
        with self._serial:
            child = self._process()
            timer = threading.Timer(self.timeout_seconds, self._kill, (child,))
            timer.daemon = True
            timer.start()
            try:
                msg = json.dumps(dict(op=op, **fields), separators=(",", ":")).encode("ascii")
                child.stdin.write(msg + b"\n")
                child.stdin.flush()
                line = child.stdout.readline(1024 * 1024)
                if not line.endswith(b"\n"):
                    raise RuntimeError("Nemotron worker did not return a complete reply; check server stderr")
                reply = json.loads(line)
                if not isinstance(reply, dict):
                    raise ValueError("Invalid Nemotron worker reply")
            except Exception:
                self._kill(child)
                raise
            finally:
                timer.cancel()
                timer.join()
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply

    def prepare(self):
        return self._request("prepare")["runtime"]

    def feed(self, session_id, start_sample, pcm):
        samples = np.ascontiguousarray(pcm, dtype="<f4")
        encoded = base64.b64encode(memoryview(samples).cast("B")).decode("ascii")
        return self._request("feed", session_id=session_id, start_sample=start_sample, pcm=encoded)

    def finish(self, session_id):
        return self._request("finish", session_id=session_id)

    def drop(self, session_id):
        return self._request("drop", session_id=session_id)

    def close(self):
        with self._lock:
            self._closed = True
            child = self._child
        self._kill(child)
