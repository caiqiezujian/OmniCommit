#!/usr/bin/env python3
"""将单人术语 TTS 的 audio、句子、text、timestamps 重铸为 1 秒 Fourth SFT。

python3 -u Data-Scripts/recast_terms_1s.py terms.jsonl --output-dir datasets/1221/sft_full/terms

句子提供原始空格，时间戳决定出字时间。术语仅用于保护跨片段的完整写法，
不加入系统指令或音频提示。默认按中文单人录音处理，可用 --language 指定其他语种。
"""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import argparse
import re

import recast_1s
from fourth_asr.timestamped_source import LANGUAGE


def compact(text):
    return "".join(text.split())


def align_parts(parts, reference, language, *, children=False):
    """仅允许空白差异。分段边界缺失的空格从完整句子中恢复，不按字数推算时间。"""
    if not isinstance(parts, list) or not parts or not all(isinstance(p, dict) for p in parts):
        raise ValueError("timestamps 或 spans 必须为非空对象数组")
    if not children and any("index" in p for p in parts):
        if any(type(p.get("index")) is not int for p in parts):
            raise ValueError("时间戳 index 必须是整数")
        parts = sorted(parts, key=lambda p: p["index"])
        if any(p["index"] != i for i, p in enumerate(parts, 1)):
            raise ValueError("时间戳 index 必须连续且不重复")

    texts = []
    for i, part in enumerate(parts, 1):
        values = [part[k] for k in ("text_plain", "text", "source_text") if k in part]
        if not values or not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f"第 {i} 段缺少有效文本")
        if any(compact(v) != compact(values[0]) for v in values[1:]):
            raise ValueError(f"第 {i} 段的文本字段不一致")
        texts.append(values[0])
    joined = "".join(texts)
    if compact(joined) != compact(reference):
        raise ValueError("时间戳正文与句子不一致，无法按原标注对齐")
    if joined != reference:
        # 每个切点位于前一段最后一个非空白字符之后，段间空格随下一段输出。
        ends = [i + 1 for i, ch in enumerate(reference) if not ch.isspace()]
        cursor = start = 0
        for i, text in enumerate(texts):
            cursor += len(compact(text))
            end = len(reference) if i == len(texts) - 1 else ends[cursor - 1]
            texts[i] = reference[start:end]
            start = end

    aligned = []
    for part, body in zip(parts, texts):
        item = dict(part, text=body, text_plain=body, source_text=body)
        if children:
            item.setdefault("language", language)
            item.setdefault("speaker", "spk1")
        elif item.get("spans") == []:
            item.pop("spans")
        elif item.get("spans") is not None:
            item["spans"] = align_parts(item["spans"], body, language, children=True)
        aligned.append(item)
    return aligned


def term_record(source, root, args, *, sidecar):
    path, sentence, term = (source.get(k) for k in ("audio", "句子", "术语"))
    if not all(isinstance(v, str) and v.strip() for v in (path, sentence, term)):
        raise ValueError("需要非空的 audio、句子和术语")
    if "<" in sentence or ">" in sentence:
        raise ValueError("单人术语正文不能包含协议标签或保留的尖括号")
    if "text" in source and (not isinstance(source["text"], str) or
                             compact(source["text"]) != compact(sentence)):
        raise ValueError("分行 text 与句子正文不一致")
    stamps = align_parts(source.get("timestamps"), sentence, args.language)
    marked = f"<{args.language}><spk1>{sentence}"
    record = dict(audios=[path], timestamps=stamps,
                  messages=[dict(role="assistant", content=marked)],
                  output=dict(segments=[dict(source_text=t["text"]) for t in stamps]))

    # 只保护已在正文中出现的术语。若标注将 Ascend 和 P2 分在不同秒，
    # 两段在 P2 对应的真实时间戳结束后一起提交，不能提前猜出后半个型号。
    counts = Counter()

    def schedule(units, render):
        # 前文可能已删除接续句号。以修订后的实际出字位置保护术语，避免错位一字。
        body = compact("".join(unit.text for unit in units))
        matches = list(re.finditer(re.escape(compact(term)), body))
        inside = {p for match in matches for p in range(match.start() + 1, match.end())}
        counts.update(term_occurrences=len(matches), rows_without_literal_term=int(not matches))
        combined = []
        offset = 0
        for unit in units:
            if offset in inside:
                previous = combined[-1]
                combined[-1] = replace(previous, end_ms=max(previous.end_ms, unit.end_ms),
                                       spans=previous.spans + unit.spans)
                counts["term_joins"] += 1
            else:
                combined.append(unit)
            offset += len(compact(unit.text))
        return render(combined), []

    row, stats, gap = recast_1s.recast_record(record, root, args, schedule=schedule, sidecar=sidecar,
                                            span_first=True)
    row["recast"]["merged_units"] = counts["term_joins"]
    stats.update(counts)
    return row, stats, gap


def process(raw, root, args):
    return recast_1s.process_line(raw, root, args, convert=term_record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="每行一条术语录音的 JSONL")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, help="相对音频路径的根目录，默认取输入文件所在目录")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--language", default="zh", help="单人录音的主语种，默认 zh")
    parser.set_defaults(number_format="normalized", legacy=False, focused_prompt=True)
    args = recast_1s.parse_recast_args(parser, argv)
    if not re.fullmatch(LANGUAGE, args.language):
        parser.error("--language 需要语种代码，例如 zh、en 或 ko")
    return recast_1s.write_dataset(args, parser, processor=process, report_fields={
        "source_format": "tts_terms", "language": args.language, "switch_delay_rule": "none",
        "speaker_change_rule": "single_speaker",
        "switch_delay_from_onset_turns": 0, "release_on": "span-or-segment-with-complete-term"})


if __name__ == "__main__":
    raise SystemExit(main())
