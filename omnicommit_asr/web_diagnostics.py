"""Per-session observations for the raw Web decoder. No transcript decisions."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import uuid
import wave

from .http_output_guard import repeated_tail
from .protocol import SPK_CHANGE
from .runtime.streaming import SAMPLE_RATE
from .runtime.versions import runtime_versions


def _now():
    return datetime.now(timezone(timedelta(hours=8)))


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class WebDiagnostics:
    """One instance per WebSocket. Snapshot the selected history *before* generation."""

    def __init__(self, root, save_audio, source):
        self.started = _now()
        self.session_id = f"{self.started:%Y%m%d-%H%M%S}-{source}-{uuid.uuid4().hex[:12]}"
        self.source = source
        self.folder = root / self.session_id if root else None
        self.save_audio = save_audio
        self.log_error = None
        self.current = {}
        self.counts = Counter()
        self.wait_streak = 0
        self.wait_seconds = 0.
        self.last_direct = None
        self.audio_seconds = 0.
        self.total_service = 0.

    def _failed(self):
        logging.getLogger(__name__).exception("Cannot write Web session %s", self.session_id)
        self.log_error = "服务端日志写入失败，请检查日志目录权限和磁盘空间。转录继续。"
        self.folder = None

    def _append(self, name, row):
        with (self.folder / name).open("a", encoding="utf-8") as stream:
            stream.write(_json(row) + "\n")

    def start(self, session, model_path, token_logprobs, cursor, source_file):
        opts, backend = session.options, session.backend
        info = {"session_id": self.session_id, "system_prompt": session._context_system_prompt()}
        if self.folder:
            try:
                self.folder.mkdir(parents=True, mode=0o700, exist_ok=False)
                if self.save_audio:
                    (self.folder / "audio").mkdir()
                metadata = dict(info, started_at=self.started.isoformat(timespec="milliseconds"),
                                source_kind=self.source, decode_policy="single_pass", sample_rate=SAMPLE_RATE,
                                model_path=str(model_path) if model_path else None,
                                backend=getattr(backend, "backend_name", type(backend).__name__),
                                protocol=opts.protocol, context_policy=opts.context_policy,
                                chunk_seconds=opts.chunk_seconds, window_seconds=opts.window_seconds,
                                discard_seconds=opts.discard_seconds, token_logprobs=token_logprobs,
                                save_audio=self.save_audio, versions=runtime_versions())
                for key in ("max_context_tokens", "max_new_tokens", "enable_prefix_caching",
                            "enforce_eager", "cudagraph_mode", "mm_processor_cache_gb"):
                    metadata[key] = getattr(backend, key, None)
                if cursor:
                    name = source_file.replace("\\", "/").split("/")[-1] if isinstance(source_file, str) else ""
                    metadata.update(source_file=name[:255], source_id=getattr(cursor.upload, "source_id", None),
                                    file_start_seconds=cursor.start_seconds, file_end_seconds=cursor.end_seconds,
                                    source_sample_rate=cursor.upload.sample_rate)
                (self.folder / "session.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                info["log_path"] = (self.folder.relative_to(Path.cwd()).as_posix()
                                    if self.folder.is_relative_to(Path.cwd())
                                    else f"{self.folder.parent.name}/{self.session_id}")
            except (OSError, ValueError, TypeError):
                self._failed()
                info["log_error"] = self.log_error
        return info

    def begin(self, history, pcm, heard, turn):
        # The stored range and turn numbers refer to input, before the current
        # pair is appended or a generation limit clears the window.
        self.current = {
            "turn": turn, "model_audio_seconds": len(pcm) / SAMPLE_RATE if pcm is not None else 0.,
            "history_start_seconds": history[0].start if history else heard,
            "history_end_seconds": heard, "history_turns": len(history),
            "history_first_turn": history[0].number if history else None,
            "history_last_turn": history[-1].number if history else None,
            "recent_history": [{"turn": t.number, "text": t.reply} for t in history[-3:]],
        }
        if history and history[-1].number - history[0].number + 1 != len(history):
            self.current["history_turn_ids"] = [t.number for t in history]

    def generated(self, reply):
        # Capture even a response which subsequently fails protocol validation.
        if isinstance(reply, dict):
            self.current.update(reply.get("decode_trace", {}))
            reply = reply.get("text")
        if isinstance(reply, str):
            self.current["model_reply"] = reply

    def _describe(self, row):
        d = self.current
        self.current = {}
        d.pop("model_reply", None)  # success: already in row.text
        gap = row.get("truncation", {})
        primary = gap.get("primary", {})
        for key in ("prompt_tokens", "num_cached_tokens", "generated_tokens"):
            d.setdefault(key, primary.get(key, row.get(key)))
        if gap:
            d.setdefault("finish_reason", "length")
        tokens, cached = d["prompt_tokens"], d["num_cached_tokens"]
        if tokens and cached is not None:
            d["cache_hit_ratio"] = round(cached / tokens, 5)
        flags = []
        action = row["action"]
        text = gap.get("candidate_text") or row["text"] or d.get("raw_text", "")
        d["speaker_changes"] = text.count(SPK_CHANGE)
        if row["event"] == "audio":
            self.audio_seconds = row["end_seconds"]
            self.total_service += row["service_seconds"]
            self.counts["audio_turns"] += 1
            if action:
                self.counts[action] += 1
            if action == "WAIT":
                self.wait_streak += 1
                self.wait_seconds += row["end_seconds"] - row["start_seconds"]
                self.counts["longest_wait_turns"] = max(self.wait_streak, self.counts["longest_wait_turns"])
                if self.wait_seconds >= 5 - 1e-8:
                    flags.append("连续等待满5秒")
            else:
                self.wait_streak = 0
                self.wait_seconds = 0.
            if action == "DIRECT":
                if self.last_direct == row["display_text"]:
                    flags.append("与上次正文相同")
                self.last_direct = row["display_text"]
            if d["speaker_changes"]:
                flags.append("说话人切换")
                self.counts["speaker_changes"] += d["speaker_changes"]
            if row.get("discarded_seconds", 0) > 0 and not gap:
                flags.append("窗口裁剪")
            if row["service_seconds"] >= 1:
                flags.append("服务耗时超过1秒")
        tail = repeated_tail(text, 3, final=True)
        if tail:
            flags.append("末尾连续重复")
            d["repeated_tail"] = {"text": tail[0], "count": tail[1]}
        if row.get("protocol_error"):
            flags.append("模型输出格式异常")
        if gap:
            flags.append("生成触顶")
        self.counts.update(flags)
        d.update(flags=flags, wait_streak=self.wait_streak, wait_seconds=round(self.wait_seconds, 4))
        return d

    def _write_audio(self, turn, raw):
        relative = f"audio/turn-{turn:06d}.wav"
        with wave.open(str(self.folder / relative), "wb") as wav:
            wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
            wav.writeframes(raw)
        return relative

    def record(self, row, raw):
        d = self._describe(row)
        row.update(session_id=self.session_id, timestamp=_now().isoformat(timespec="milliseconds"), diagnostics=d)
        if self.folder:
            try:
                if self.save_audio and raw is not None:
                    d["audio_file"] = self._write_audio(row["turn"], raw)
                event = {"时间": row["timestamp"], "轮": row["turn"],
                         "事件": "逐轮" if row["event"] == "audio" else "收尾",
                         "音频_s": [row["start_seconds"], row["end_seconds"]],
                         "输入历史_s": [d.get("history_start_seconds"), d.get("history_end_seconds")],
                         "动作": row["action"], "原始回复": row["text"],
                         "服务耗时_ms": round(row["service_seconds"] * 1000, 1),
                         "输入token": d["prompt_tokens"], "命中缓存token": d["num_cached_tokens"],
                         "生成token": d["generated_tokens"]}
                if "source_start_seconds" in row:
                    event["原文件_s"] = [row["source_start_seconds"], row["source_end_seconds"]]
                if d["flags"]:
                    event["关注"] = d["flags"]
                if row["event"] == "audio" and row["action"] == "WAIT":
                    event["连续WAIT_s"] = d["wait_seconds"]
                if "audio_file" in d:
                    event["音频文件"] = d["audio_file"]
                self._append("events.jsonl", event)
                self._append("trace.jsonl", row)
            except (OSError, ValueError, TypeError, wave.Error):
                self._failed()
        if self.log_error:
            row["log_error"] = self.log_error

    def error(self, failure, raw, exc):
        failure["session_id"] = self.session_id
        self.current.update(getattr(exc, "decode_trace", {}))
        if self.folder:
            try:
                timestamp = _now().isoformat(timespec="milliseconds")
                event = {"时间": timestamp, "事件": "错误", "已处理_s": failure["heard_seconds"],
                         "原因": failure["error"]}
                if "turn" in self.current:
                    event["轮"] = self.current["turn"]
                    if self.save_audio and raw is not None:
                        event["音频文件"] = self.current["audio_file"] = self._write_audio(event["轮"], raw)
                self._append("events.jsonl", event)
                self._append("trace.jsonl", dict(failure, diagnostics=self.current, timestamp=timestamp))
            except (OSError, ValueError, TypeError, wave.Error):
                self._failed()

    def finish(self, outcome):
        if self.folder:
            summary = {"session_id": self.session_id, "outcome": outcome, "ended_at": _now().isoformat(),
                       "audio_seconds": self.audio_seconds, "service_seconds": round(self.total_service, 4),
                       "counts": self.counts}
            try:
                (self.folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
            except OSError:
                self._failed()
