"""Readable packet journals and optional model traces for one OmniCommit HTTP session."""
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import count
import json
import logging
import math
from pathlib import Path, PureWindowsPath
import re
import threading
from urllib.parse import parse_qsl

import soundfile as sf

from .http_logging import request_event
from .protocol import DIRECT, SPK_CHANGE, WAIT
from .runtime.streaming import GenerationTruncated, SAMPLE_RATE


BEIJING = timezone(timedelta(hours=8))


_PRIVATE_FIELD = re.compile(
    r"token|password|passwd|secret|authorization|cookie|credential|api[_-]?key|signature|audio|"
    r"^(auth|key|pwd|session|text|src|transcript|recording|pcm|wav)$", re.I)


def _end_value(value, depth=0):
    """Keep JSON types and unexpected gateway keys, without dumping credentials or media."""
    if depth >= 5:
        return "（层级过深，已省略）"
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if len(result) >= 32:
                result["…"] = "其余字段已省略"
                break
            private = _PRIVATE_FIELD.search(key) or (key.lower() == "data" and isinstance(item, str))
            result[key[:100]] = "（已隐藏）" if private else _end_value(item, depth + 1)
        return result
    if isinstance(value, list):
        return [_end_value(item, depth + 1) for item in value[:16]] + (["…"] if len(value) > 16 else [])
    if isinstance(value, str):
        return value if len(value) <= 160 else "（长字符串已省略）"
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _end_params(raw):
    if len(raw) > 4096:
        return "（参数超过 4096 字节，已省略）"
    params = {}
    for name, value in parse_qsl(raw.decode("utf-8", "replace"), keep_blank_values=True):
        params.setdefault(name, []).append(value)
    return _end_value({k: items[0] if len(items) == 1 else items for k, items in params.items()})


def end_request_fields(request, body, *, malformed_json=False):
    """Describe only /end. The caller supplies the already-read body, never a live stream."""
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    fields = {"内容类型": media[:96] or "未指定", "URL参数": _end_params(request.scope.get("query_string", b""))}
    flags = {k: v for k, v in request.headers.items()
             if k.lower().replace("-", "_").removeprefix("x_") in ("post_msg_end_msg", "post_end_msg")}
    if flags:
        fields["结束相关请求头"] = _end_value(flags)
    if isinstance(body, bytes):
        fields["请求体字节数"] = len(body)
    elif request.headers.get("content-length", "").isdigit():
        fields["请求体字节数"] = int(request.headers["content-length"])
    if fields.get("请求体字节数", 0) > 4096:
        return dict(fields, 请求体="（超过 4096 字节，已省略）")
    if body == b"":
        return dict(fields, 请求体格式="空", 请求体="（无请求体）")
    if isinstance(body, bytes) and media == "application/x-www-form-urlencoded":
        return dict(fields, 请求体格式="表单", 请求体=_end_params(body))
    if isinstance(body, bytes):
        try:
            body = json.loads(body)
        except (ValueError, RecursionError):
            body = body.decode("utf-8", "replace")
            malformed_json = True
    if malformed_json:
        # Never echo arbitrary unparseable text, which may contain secrets.
        if isinstance(body, str) and re.fullmatch(
                r"""[\s{"']*(?:post_(?:msg_)?end_msg["']?\s*[:=]\s*["']?)?(?:true|false|null|0|1)[\s}"']*""",
                body, re.IGNORECASE):
            return dict(fields, 请求体格式="非标准 JSON", 请求体=body)
        return dict(fields, 请求体格式="无法解析", 请求体="（未记录原文）")
    return dict(fields, 请求体格式="JSON", 请求体=_end_value(body))


def history_log_fields(history, *, replies=None):
    """Summarize actual prompt audio/reply pairs; None is an omitted assistant message."""
    recent = history[-5:]
    if replies is None:
        replies = [None if t.omit_wait_in_prompt and t.reply == WAIT else t.reply for t in recent]
    rows = [{"轮": t.number, "音频_s": [round(t.start, 7), round(t.end, 7)], "回复": reply}
            for t, reply in zip(recent, replies[-5:])]
    fields = {"前置音频条数": len(history), "最近前置音频和回复": rows}
    if len(history) > len(rows):
        fields["更早未展开条数"] = len(history) - len(rows)
        fields["前置音频起点_s"] = round(history[0].start, 7)
    return fields


class TurnJournal:
    """Summarize each backend call and publish capped candidates before a retry."""

    def __init__(self, trace, session, turn, interval, *, review_history=()):
        self.trace = trace
        self.session = session
        self.turn = turn
        self.interval = interval
        self.review_history = tuple(review_history)
        self.capped = False
        self.retry = None
        self.calls = []

    def calls_with_timings(self, decodes):
        # Only pair complete per-turn lists. Never assign one retry's timing to another.
        if not decodes or len(decodes) != len(self.calls):
            return self.calls
        keys = ("在途解码数", "提示准备_ms", "引擎等待及生成_ms", "vLLM排队_ms",
                "调度至首token_ms", "首至末token_ms", "生成token", "输入token", "命中缓存token")
        return [{**call, **{k: timing[k] for k in keys if k in timing}}
                for call, timing in zip(self.calls, decodes)]

    def _audio_interval(self, kind):
        if kind == "wait_review":
            return [round(self.session.wait_review_start_seconds, 7), self.interval[1]]
        if kind in ("speaker_merge", "speaker_incremental"):
            count = self.session.pending_speaker.merge_count
            if count:
                return [round(self.session.history[-count].start, 7), self.interval[1]]
        return self.interval

    def observe_call(self, kind, messages, audios, prefix, raw, error):
        """Read the actual backend inputs, including shortened history and omitted replies."""
        by_audio = {id(t.audio): t for t in self.session.history}
        by_audio.update((id(t.audio), t) for t in self.review_history)
        history, replies = [], []
        waves = iter(audios)
        for i, message in enumerate(messages):
            if message["role"] != "user" or message["content"] != "<audio>":
                continue
            wave = next(waves)
            if i == len(messages) - 1:  # The current input is described separately.
                break
            turn = by_audio[id(wave)]
            history.append(turn)
            following = messages[i + 1]
            replies.append(following["content"] if following["role"] == "assistant" else None)
        interval = self._audio_interval(kind)
        label = {"primary": "当前分块首解", "retry": "缩短前置音频重试", "repetition": "重复正文重试",
                 "speaker_merge": "换人合并解码", "speaker_fallback": "换人回退单包解码",
                 "speaker_probe": "换人预判", "speaker_incremental": "换人增量解码",
                 "wait_review": "连续WAIT复核", "recovery": "连续WAIT恢复"}[kind]
        call = {"方式": label, "本次待识别音频_s": interval, **history_log_fields(history, replies=replies),
                "模型原始输出": raw}
        if prefix:
            call["预填前缀"] = prefix
        if error is not None:
            call["异常"] = f"{type(error).__name__}: {str(error)[:240]}"
            if isinstance(error, GenerationTruncated):
                # The full, potentially very long candidate was logged before the retry.
                call.pop("模型原始输出")
                call["候选位置"] = "本轮的解码触顶事件"
        self.calls.append(call)

    def __call__(self, attempt, kind, messages, audios, prefix, error, elapsed):
        # Match the actual prompt's waveforms, including shortened retries and omitted WAITs.
        by_audio = {id(t.audio): t for t in self.session.history}
        by_audio.update((id(t.audio), t) for t in self.review_history)
        waves = iter(audios)
        history = []
        replies = []
        previous = None
        for message in messages:
            if message["role"] == "user":
                previous = None
                if message["content"] == "<audio>":
                    previous = by_audio.get(id(next(waves)))
                    if previous is not None:
                        history.append(previous)
            elif message["role"] == "assistant" and previous is not None:
                replies.append({"轮": previous.number, "文本": message["content"]})
        span = [round(history[0].start, 7), round(history[-1].end, 7)] if history else []
        if self.capped:
            self.retry = {"历史范围_s": span, "耗时_ms": elapsed}
            if error is not None:
                self.retry["结果"] = "再次触顶" if isinstance(error, GenerationTruncated) else "重试异常"
        if not isinstance(error, GenerationTruncated):
            return
        self.capped = True
        text = error.candidate_text
        fields = {"轮": self.turn, "第几次推理": attempt, "当前音频_s": self.interval,
                  "历史范围_s": span, "最近历史输出": replies[-3:], "生成token": error.generated_tokens,
                  "上限token": error.max_new_tokens, "耗时_ms": elapsed, "未提交的完整候选": text}
        if kind == "wait_review":
            fields["复核方式"] = "merged_audio"
            start = self.session.wait_review_start_seconds
            fields["复核音频_s"] = [round(start, 7), self.interval[1]]
        if kind in ("speaker_merge", "speaker_incremental") and self.session.pending_speaker.merge_count:
            fields["换人合并音频_s"] = self._audio_interval(kind)
        if prefix:
            fields["预填前缀"] = prefix
        last_spoken = next((reply for reply in reversed(replies) if reply["文本"] != WAIT), None)
        if last_spoken is not None and last_spoken not in replies[-3:]:
            fields["上次有正文的历史轮"] = last_spoken
        if text is not None:
            if SPK_CHANGE in text:
                fields["说话人切换"] = {"未提交候选中的标记数": text.count(SPK_CHANGE)}
            runs = re.finditer(r"(.{1,48}?)\1{2,}", text, flags=re.DOTALL)
            run = max(runs, key=lambda m: m.end() - m.start(), default=None)
            if run is not None:
                fields["连续重复"] = {"起始字符": run.start(), "片段": run[1],
                                     "次数": (run.end() - run.start()) // len(run[1])}
            longest = ""
            for reply in reversed(replies):
                phrase = reply["文本"].removeprefix(DIRECT).strip()
                if phrase != WAIT and len(phrase) >= 2 and len(phrase) > len(longest) and phrase in text:
                    longest = phrase
                    fields["历史匹配"] = {"轮": reply["轮"], "片段": phrase, "次数": text.count(phrase)}
        self.trace.note("解码触顶", **fields)


def meeting_folder_name(meeting_id):
    """Keep ordinary IDs readable and give escaped or shortened IDs distinct names."""
    slug = re.sub(r"[^\w-]", "_", meeting_id[:48])
    if slug and slug == meeting_id and not PureWindowsPath(slug).is_reserved():
        return slug
    digest = hashlib.sha256(meeting_id.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
    return f"{slug or 'meeting'}~{digest}"


class DebugArchive:
    """Shared by the upload handler and decoder worker for one meeting run."""

    def __init__(self, directory, meeting_id, session_id, *, detailed=False):
        root = Path(directory).expanduser().absolute()
        meeting_path = root / meeting_folder_name(meeting_id)
        start = datetime.now(BEIJING).strftime("%Y-%m-%d_%H-%M-%S")
        self.directory = meeting_path / f"{start}_{session_id[:12]}"
        self.meeting_id = meeting_id
        self.session_id = session_id
        self.detailed = detailed
        self.packet_numbers = count(1)
        self._lock = threading.Lock()
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            meeting_path.mkdir(exist_ok=True, mode=0o700)
            self.directory.mkdir(exist_ok=True, mode=0o700)
        except OSError as exc:
            self._report("open", exc)

    def _report(self, operation, exc, request_id=None):
        request_event("debug_archive_error", level=logging.ERROR, archive_operation=operation,
                      directory=str(self.directory), meeting_id=self.meeting_id, request_id=request_id,
                      error_type=type(exc).__name__, error=str(exc))

    def write_turn_audio(self, turn, pcm, request_id, *, review=False):
        relative_path = (f"../audio/{self.session_id}-turn-{turn:06d}.wav" if review
                         else f"audios/turn-{turn:06d}.wav")
        return self._write_audio(relative_path, pcm, request_id)

    def write_unprocessed_audio(self, pcm, request_id):
        return self._write_audio(f"../audio/{self.session_id}-unprocessed-{request_id}.wav", pcm, request_id)

    def _write_audio(self, relative_path, pcm, request_id):
        target = self.directory / relative_path
        temporary = target.with_suffix(".wav.tmp")
        try:
            target.parent.mkdir(exist_ok=True, mode=0o700)
            sf.write(str(temporary), pcm, SAMPLE_RATE, format="WAV", subtype="FLOAT", endian="LITTLE")
            temporary.replace(target)
            return relative_path
        except (OSError, RuntimeError, ValueError) as exc:
            self._report(str(target), exc, request_id)
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                self._report(str(temporary), cleanup_error, request_id)
            return None

    def _append(self, filename, record, request_id):
        try:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            with self._lock, (self.directory / filename).open("a", encoding="utf-8", errors="backslashreplace",
                                                               newline="\n") as handle:
                handle.write(line)
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            self._report(filename, exc, request_id)

    def note(self, event, request_id=None, **fields):
        row = {"时间": datetime.now(BEIJING).isoformat(timespec="milliseconds"), "事件": event, **fields}
        if request_id:
            row["请求号"] = request_id
            if request_id == self.session_id:
                row["会议号"] = self.meeting_id
        self._append("events.jsonl", row, request_id)

    def event(self, request_id, event, **fields):
        if self.detailed:
            row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                       meeting_id=self.meeting_id, request_id=request_id, session_id=self.session_id,
                       event=event, **fields)
            self._append("trace.jsonl", row, request_id)


def window_change_fields(result):
    """Describe the committed change of window; a gap can remove the current turn as well."""
    discarded = result.get("discarded_seconds", 0)
    if discarded <= 0:
        return None
    head = result["window_start_seconds"]
    start, end = result["start_seconds"], result["end_seconds"]
    truncation = result.get("truncation", {})
    reason = {"recovered": "解码重试后缩短历史", "gap": "解码缺口清空历史"}.get(
        truncation.get("status"), "窗口达到上限")
    if truncation.get("preserve_history"):
        reason = "窗口达到上限"
    if result.get("repetition", {}).get("history_cropped"):
        reason = "重复正文触发局部窗口"
    review = result.get("recovery", {})
    if review.get("merged_history"):
        reason = "连续WAIT复核后采用合并音频历史"
    elif review.get("input_mode") == "merged_audio" and (
            review.get("phase") == "sliding" or review.get("status") == "wait"):
        reason = "滑动复核只保留最近音频"

    def interval(begin, stop):
        return [round(begin, 7), round(stop, 7)] if begin < stop else None

    fields = {"轮": result["turn"], "原因": reason,
              "移出旧历史_s": interval(head - discarded, min(head, start)),
              "保留旧历史_s": interval(head, start), "本轮音频_s": interval(start, end),
              "轮后窗口_s": interval(head, end)}
    if "primary_window_start_seconds" in truncation:
        fields["首次推理窗口起点_s"] = round(truncation["primary_window_start_seconds"], 7)
    return fields


def wait_review_fields(recovery, action, display_text):
    fields = {"连续WAIT触发秒数": recovery["wait_threshold_seconds"],
              "复核窗口上限_s": recovery["window_limit_seconds"],
              "复核方式": recovery["input_mode"], "已将复核音频合为一轮历史": recovery["merged_history"],
              "复核音频轮次": [recovery["start_turn"], recovery["end_turn"]],
              "复核音频_s": [round(recovery["start_seconds"], 7), round(recovery["end_seconds"], 7)],
              "复核候选": recovery.get("retry_text"),
              "状态": recovery["status"], "最终动作": action, "最终提交正文": display_text}
    if recovery.get("phase"):
        fields["复核阶段"] = "滑窗前移" if recovery["phase"] == "sliding" else "首次达到阈值"
    if recovery.get("primary_text") is not None:
        fields["首次候选"] = recovery["primary_text"]
    if recovery.get("reason"):
        fields["原因"] = recovery["reason"]
    if "recount_from_turn" in recovery:
        fields["重新累计WAIT起始轮"] = recovery["recount_from_turn"]
    return fields


def turn_fields(result):
    action = result["action"]
    if action is None:
        action = "跳过收尾（缺口已记录）" if result.get("end_reason") == "gap_already_reported" else "解码缺口"
    row = {"轮": result["turn"], "动作": action,
           "本轮耗时_ms": round(result["generation_seconds"] * 1000, 1)}
    guard = result.get("output_guard")
    if guard:
        reason = guard["reason"]
        decision = {
            "原因": {"generation_loop": "本轮生成尾部连续重复",
                   "exact_thank_you": "整轮正文匹配 Thank you."}.get(reason, reason),
            "修改前": guard["before"], "修改后": guard["after"],
            "本轮提交正文": result["display_text"],
            "生成中提前停止": guard.get("during_generation", False),
        }
        for source, label in (("unit", "重复片段"), ("repeats", "连续次数"), ("threshold", "触发阈值"),
                              ("generated_tokens", "已生成token"), ("max_new_tokens", "上限token"),
                              ("engine_finish_reason", "引擎结束原因")):
            if guard.get(source) is not None:
                decision[label] = guard[source]
        row["本轮输出拦截"] = decision
    if "thank_you_confirmed_after" in result:
        row["固定短句放行"] = {"上次拦截轮": result["thank_you_confirmed_after"],
                              "本轮提交正文": result["display_text"]}
    repetition = result.get("repetition")
    if repetition:
        decision = {
            "触发": {"repeat_turns": "有正文的轮次重复同一句", "continued_repeat": "再次出现已拦截正文"}[repetition["kind"]],
            "阈值_正文轮数": repetition["threshold"],
            "命中轮及原文": [{"轮": item["turn"], "正文": item["text"]} for item in repetition["matched_turns"]],
            "拦截的原候选": repetition["candidate"],
            "已执行局部重推": repetition["retry_attempted"],
            "结果": {"accepted": "采用重推结果", "suppressed": "本轮按WAIT处理", "error": "重推失败"}[repetition["status"]],
            "本轮提交正文": result["display_text"],
            "下一轮历史起始轮": repetition["history_start_turn"],
        }
        if repetition["retry_attempted"]:
            decision["重推输入"] = {"历史WAIT音频轮": repetition["retry_wait_turns"],
                                   "当前音频轮": repetition["current_turn"], "预填前缀": DIRECT}
            decision["重推正文"] = repetition["retry_text"]
            decision["重推耗时_ms"] = round(repetition["retry_seconds"] * 1000, 1)
        reason = repetition.get("reason")
        if reason:
            decision["原因"] = {"still_repeated": "重推仍只重复原句", "no_text": "重推无正文",
                               "speaker_pending": "换人待发期间保留原历史，拦截重复正文",
                               "retry_already_used": "本轮已做过解码重试"}.get(reason, reason)
        row["重复处理"] = decision
    recovery = result.get("recovery")
    if recovery and recovery.get("mode") == "wait_review":
        row["连续WAIT复核"] = wait_review_fields(recovery, row["动作"], result["display_text"])
    if result.get("recovery_rearmed"):
        row["连续WAIT复核已重新启用"] = True
    if recovery and recovery.get("mode") == "inline":
        row["单路恢复"] = recovery["status"]
        row["触发阈值_WAIT轮"] = recovery["wait_threshold"]
        row["恢复音频轮次"] = [recovery["start_turn"], recovery["end_turn"]]
        row["待提交音频_s"] = [round(recovery["start_seconds"], 7), round(recovery["end_seconds"], 7)]
        if recovery.get("reason"):
            row["恢复原因"] = recovery["reason"]
    gap = result.get("truncation", {})
    if "error_type" in gap:
        row["缺口原因"] = f"{gap['error_type']}: {gap['error']}"
    elif gap.get("status") == "gap":
        primary = gap.get("primary", {})
        if "max_new_tokens" in primary:
            row["缺口原因"] = f"首次解码达到生成上限 {primary['max_new_tokens']} token"
        elif gap.get("reason"):
            row["缺口原因"] = gap["reason"]
    if result["event"] == "audio":
        row["新增音频_s"] = [round(result["start_seconds"], 7), round(result["end_seconds"], 7)]
        if result.get("discarded_seconds", 0) > 0:
            row["窗口起点_s"] = round(result["window_start_seconds"], 7)
            row["本轮移出窗口_s"] = round(result["discarded_seconds"], 7)
    if "reply_normalization" in result:
        row["模型回复修正"] = ("无新增正文，已按 WAIT 处理" if result["reply_normalization"] == "wait"
                             else "已移除无正文的说话人切换标记")
    if result["display_text"] or "reply_normalization" in result:
        row["模型正文"] = result["display_text"]
    return row


def response_fields(code, body):
    row = {"HTTP": code}
    if code == 200:
        row["src"] = body["text"]
    else:
        row["原因"] = body["error"]
        if body["text"]:
            row["已提交正文"] = body["text"]
    if body.get("buffered_seconds"):
        row["暂存音频_s"] = body["buffered_seconds"]
    if body.get("gaps"):
        row["解码缺口轮"] = [gap["turn"] for gap in body["gaps"]]
    return row


REJECTIONS = {
    "in_flight": "同一会议的上一请求仍在处理", "ended": "会议已结束",
    "unknown_meeting": "找不到该会议", "invalid_meeting_id": "会议号无效",
    "meeting_capacity": "活跃会议数已达上限", "inference_capacity": "并发请求数已达上限",
    "upload_timeout": "接收音频包超时", "invalid_packet": "音频包无效", "request_setup_failed": "服务准备请求失败",
}
