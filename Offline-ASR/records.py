"""读取整段录音的单轮 SFT 数据，仅保留音频、指令和正例正文。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterator, TextIO


_SPACE = re.compile(r"[ \t\r\n]*")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_BLOCK = 256 * 1024


def _array(stream: TextIO) -> Iterator[dict]:
    """开头的 [ 已读取。分块解析，单行写出的 JSON 大数组也不必全量载入。"""
    decoder = json.JSONDecoder()
    buf, pos = "", 0

    def refill():
        nonlocal buf, pos
        block = stream.read(_BLOCK)
        if not block:
            return False
        buf, pos = buf[pos:] + block, 0
        return True

    def peek():
        nonlocal pos
        while True:
            pos = _SPACE.match(buf, pos).end()
            if pos < len(buf):
                return buf[pos]
            if not refill():
                return ""

    if peek() != "]":
        while True:
            if peek() != "{":
                raise ValueError("JSON 数组中的每条录音必须是对象")
            while True:
                try:
                    row, pos = decoder.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError as exc:
                    # 分块可能截在字符串中、转义序列或 true/false/null 等字面量中。
                    if not exc.msg.startswith("Unterminated string") and exc.pos < len(buf) - 6:
                        raise
                    if not refill():
                        raise
            yield row
            if peek() != ",":
                break
            pos += 1
    if peek() != "]":
        raise ValueError("JSON 数组缺少逗号或结束符 ]")
    pos += 1
    if peek():
        raise ValueError("JSON 数组结束后仍有额外内容")


def _sft_row(row: dict, base: Path) -> dict:
    if not isinstance(row, dict):
        raise ValueError("每条录音必须是 JSON 对象")
    audios = row.get("audios")
    if not isinstance(audios, list) or len(audios) != 1:
        raise ValueError("audios 必须包含一个音频文件路径")
    audio = audios[0]
    if not isinstance(audio, str) or not audio.strip() or "\0" in audio:
        raise ValueError("音频文件路径无效")
    if _SCHEME.match(audio) and not Path(audio).is_absolute():
        raise ValueError("只支持本地音频文件，不能使用 URL 或流式音频引用")
    if not os.path.isabs(audio):
        audio = os.path.abspath(base / audio)

    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("messages 应为一对 user 和 assistant")
    selected = []
    for role, msg in zip(("user", "assistant"), messages):
        if not isinstance(msg, dict) or msg.get("role") != role:
            raise ValueError(f"应为 {role} 消息")
        text = msg.get("content")
        if not isinstance(text, str):
            raise ValueError(f"{role}.content 必须为字符串，静音标注请显式填写空字符串")
        # 仅 assistant 的显式空串表示静音。不能把缺失标注或空格误当成正确答案。
        if not text.strip() and not (role == "assistant" and text == ""):
            raise ValueError(f"{role} 正文无效，静音标注必须是空字符串，不能只含空白字符")
        if text.count("<audio>") != int(role == "user") or any(
            tag in text for tag in ("<video>", "<image>", "<end_of_audio>")
        ):
            raise ValueError("只允许 user 包含一个 <audio> 占位符")
        if role == "assistant" and any(tag in text for tag in ("<|DIRECT|>", "<|WAIT|>", "<|SPK_CHANGE|>")):
            raise ValueError("assistant 应为整段转录正文，不能带流式动作标签")
        selected.append({"role": role, "content": text})
    # 白名单重新组装，避免 rejected_response 或额外的损失权重进入训练。
    return {"audios": [audio], "messages": selected}


def iter_records(path: Path) -> Iterator[tuple[int, dict]]:
    """依次返回从 1 开始的 JSONL 行号或 JSON 数组序号，以及对应的正例。"""
    path = Path(path).absolute()
    number, unit = 1, "行"
    with path.open(encoding="utf-8-sig") as stream:
        try:
            first = stream.read(1)
            while first and first.isspace():
                first = stream.read(1)
            if first == "[":
                unit, rows = "条", _array(stream)
            else:
                stream.seek(0)
                rows = map(json.loads, stream)
            for row in rows:
                yield number, _sft_row(row, path.parent)
                number += 1
            if number == 1:
                raise ValueError("训练文件没有样本")
        except ValueError as exc:
            raise ValueError(f"{path} 第 {number} {unit}：{exc}") from exc
