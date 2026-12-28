#!/usr/bin/env python3
"""只读审查 Fourth 最终训练标签，按录音抽样，生成中文报告和本地听审页。

python3 -u Data-Scripts/audit_sft_quality.py datasets/1224/sft_entity_mix/train.jsonl --workers 32 --clips
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, ExitStack
from hashlib import blake2b
import heapq
from html import escape
from itertools import islice
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
import unicodedata

if Path(__file__).parent.name == "Data-Scripts":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sft import normalize_source_record
from recast_1s import span_units
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.http_output_guard import repeated_tail
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol
from fourth_asr.sft_checks import validate_row
from fourth_asr.sft_fillers import CANDIDATE, HAN, inspect_row
from fourth_asr.timestamped_source import TAG, parse_record
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS

TOKENS = get_protocol("speaker").tokens
BLOCK = 4 * 1024 * 1024
# 秒数按引用覆盖区间计算，短尾的补零和文本结束轮都不算。
LONG_WAIT_US = 5_000_000
# 仅对所有相交标注都跨过等待结束的窗口细分。阈值用于分组听审。
WAIT_SHAPES = {
    "uncut_dense": "标注覆盖至少 80%",
    "uncut_partial": "标注覆盖超过 20% 且不足 80%",
    "uncut_late_start": "标注覆盖至多 20%",
}
TIMING_ISSUES = {"gap", "uncut", "late", "timing_error", "timing_recovered", *WAIT_SHAPES}
VOCAL = re.compile(r"呃+|嗯+|唔+|啊+|哦+|u+m+|u+h+m*|erm+|er+|h+m+|ah+|oh+", re.I)
WORD = re.compile(r"[^\W_]+", re.UNICODE)
LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
ZH_VOCALS = "呃啊嗯哦唔"
PAUSE_RIGHT = re.compile(r"\s*[,，、…]+\s*\w")
QUESTION_END = re.compile(r"""[?？]\s*[”’"'」』）)]*\s*$""")
# 仅忽略常见句读。保留 C++、C#、3.5、12:30 及泰语、印地语等文字的附标。
SENTENCE_MARKS = re.compile(r"[\s。！？!?、；;…，]+|(?<!\d)[.,:]|[.,:](?!\d)")
# 每一项都有独立的分母和听审建议。命中可以重叠，不相加成“脏数据比例”。
ISSUES = {
    "invalid": ("无法按训练协议读取", "先检查报错所在行、音频区间、动作标签、换人事件和结束轮。"),
    "conflict": ("同一路径同一时长同时有正文和全 WAIT", "核对两行音频来源、是否误用原声路径以及版本。优先消除相互矛盾的监督。"),
    "different_text": ("同一路径同一时长有不同正文", "对照两行的完整转录。重点查漏句和语言变化，允许合理的标注修订。"),
    "old_prompt": ("系统指令未对齐热词版", "确认版本。目标为当前热词版时先统一 Prompt，再重算缓存。"),
    "defer_mismatch": ("延迟标注后下一轮没有换人标记", "回到重铸前的 spans 检查换语种边界和合并轮次。"),
    "unmarked_wait": ("无静音标记的全 WAIT", "分来源听审，确认是否把有效语音标成了等待。"),
    "residual": ("去人声路径的全 WAIT 对照", "重点听开头两秒和中段。可辨语音应单独复核，勿默认是纯静音。"),
    "silence": ("其他明确标静音的全 WAIT 对照", "对照去人声样本，确认没有把远场有效说话标成静音。"),
    "long_wait": ("有正文录音中连续 WAIT 达 5 秒", "听完整等待区和下一次出字，区分真实停顿、积压后补出与漏标。"),
    "pause_to_wait": ("整轮犹豫音，原清理规则会改 WAIT", "核对前后是否同一人、是否漏掉应答。优先保留音频和轮次。"),
    "new_long_wait": ("假设整轮犹豫音改 WAIT 后新增长等待", "先保留这些轮，核对清理是否连起了原本分开的等待。"),
    "pause_in_text": ("带正文的可疑犹豫音", "优先听审这些片段，若确认只删犹豫音，保留正文、轮次和换人位置。"),
    "ambiguous": ("整轮短语气词或疑似停顿，需判意", "听前一问和后一答。啊、嗯、哦、um 可能是回应或其他语言的实词。"),
    "pause_boundary": ("停顿处的呃、啊等，后面还有正文", "例如“啊，接下来”。先听是否在犹豫、回应或转折，确认无语义后只动局部。"),
    "particle": ("紧贴正文末尾的呃、啊等", "例如“好啊”。优先保留，避免删掉肯定、惊讶、疑问等语气。"),
    "response": ("问句后只说短语气词", "重点听“你同意吗？嗯。”这类有效问答，避免把回应改成 WAIT。"),
    "streak": ("同段连续 3 次以上只出短语气词", "回听整段，确认真实回应、停顿或碎声是否被切成很多次 DIRECT。"),
    "repeat": ("同段连续 3 次以上相同短语", "回听是否确有重复。整轮只含同一短语的多次重复时算一次，跳过 WAIT，遇切换标记重新计。"),
    "loop": ("单轮末尾短语至少重复 3 次", "核实是否口吃、强调或标注循环，避免直接截断真话。"),
    "switch_vocal": ("切换后首段只有短语气词", "核实新说话人是否只回应了一个字。不要因删字而丢失换人边界。"),
    "burst": ("等待后在 1 秒轮集中提交长正文", "检查前面音频的细粒度 spans。只在有可靠结束时间时提前提交。"),
    "switch_after_wait": ("至少 5 秒 WAIT 后首段带切换标记", "先看标记前是否有很长的时间戳段，再查真实静音和漏标。"),
    "late": ("已结束的标注至少积压 2 秒", "整条去标点正文一致。检查是否能按已完成的 spans 更早提交，保留术语和边界约束。"),
    "uncut": ("长等待中只有未结束的标注", "回听是否已有可独立提交的短句。若有，优先细化时间戳。"),
    "uncut_dense": ("长等待中" + WAIT_SHAPES["uncut_dense"], "先听这组。核实是否一整句共用一个时间戳，能否按短语重新对齐。"),
    "uncut_partial": ("长等待中" + WAIT_SHAPES["uncut_partial"], "对照首个标注的起点，分别听前面的空档和后面的长句。"),
    "uncut_late_start": ("长等待中" + WAIT_SHAPES["uncut_late_start"], "先听标注开始前的部分。若有清楚的话，检查是否缺标或时间偏移。"),
    "gap": ("长等待区间无标注覆盖", "回听是否真的静音，排查拼接空隙和缺标。"),
    "timing_error": ("原始时间戳无法核对", "检查音频版本、时间边界、文本和 spans。"),
    "timing_recovered": ("旧版报错、新版可核对", "对照旧报错与详细标注，抽查短尾和换行处理后的正文与音频。"),
    "boundary": ("切换前后可比片段", "对比标记前后各三轮，注意标记也可能只是换语种。"),
    "restart": ("切换前三秒全 WAIT，切换后三秒有正文", "连同切换当轮一起回听，查前面是停顿、延后提交还是有语音未标。"),
}


def transcript_key(text):
    return SENTENCE_MARKS.sub("", unicodedata.normalize("NFKC", text).casefold())


def transcript_parts(parts):
    """跨 span 或跨轮的 3. + 5 仍为 3.5。保留各部分的归属位置。"""
    values = [unicodedata.normalize("NFKC", text).casefold() for text in parts]
    full = "".join(values)
    offset = 0
    result = []
    for text in values:
        left = "0" if offset and full[offset-1].isdecimal() else ""
        offset += len(text)
        right = "0" if offset < len(full) and full[offset].isdecimal() else ""
        key = SENTENCE_MARKS.sub("", left + text + right)
        result.append(key[len(left):len(key)-len(right)])
    return result


def source_group(path, silence):
    name = path.replace("\\", "/").casefold()
    if name.endswith("_residual.wav") or "/residual_" in name:
        return "去人声"
    if silence:
        return "标注静音"
    if any(key in name for key in ("/tts-terms", "/entity_yb_tts/")):
        return "单人术语"
    if "/timestamped.background/" in name:
        return "换语种混音"
    if "codeswitch" in name:
        return "其他 Code-Switch"
    return "其他路径"


def wait_runs(waits, boundaries):
    """返回半开区间 [a, b)，全部使用真实语音微秒。"""
    start = None
    for i, wait in enumerate(waits):
        if wait and start is None:
            start = i
        elif not wait and start is not None:
            yield start, i, boundaries[i] - boundaries[start]
            start = None
    if start is not None:
        yield start, len(waits), boundaries[-1] - boundaries[start]


def vocal_only(text):
    """单纯的表面形式。不能根据短词判定是否有语义。"""
    words = WORD.findall(text)
    return bool(words) and all(VOCAL.fullmatch(w) or all(c in ZH_VOCALS for c in w) for w in words)


def vocal_positions(body, previous):
    """按说话段和标点记录位置。只描述文本形态，不推断是否应该删。"""
    for part in body.split(SPK_CHANGE):
        standalone = vocal_only(part)
        for match in CANDIDATE.finditer(part):
            char = match[0][0]
            if char not in ZH_VOCALS:
                continue
            left, right = part[:match.start()], part[match.end():]
            if standalone:
                kind = "response" if QUESTION_END.search(previous) else "only"
            elif left and left[-1].isalnum() and not WORD.search(right):
                kind = "particle"
            elif (not left or not left[-1].isalnum()) and PAUSE_RIGHT.match(right):
                kind = "pause_boundary"
            else:
                kind = "other"
            yield char, kind
        if part.strip():
            previous = part


def evidence(row):
    """所有索引在此函数内部从 0 起算。只从真实音频轮的 assistant 统计正文。"""
    validate_row(row, TOKENS)
    refs = [decode_chunk_ref(v) for v in row["audios"]]
    n = len(refs)
    end = [0] + [round(ref["end"] * 1_000_000) for ref in refs]
    path = refs[0]["path"]
    messages = row["messages"]
    hints = [m["content"] != "<audio>" for m in messages[1:2*n:2]]
    bodies = [m["content"][len(DIRECT):] if m["content"] != WAIT else "" for m in messages[2:2*n+1:2]]
    waits = [not b for b in bodies]
    events = row.get("recast", {}).get("events", [])
    switch_deferred = {e["turn"] - 1 for e in events if e["kind"] == "switch_deferred"}
    punctuation_deferred = {e["turn"] - 1 for e in events if e["kind"] == "punctuation_deferred"}
    short_deferred = {e["turn"] - 1 for e in events if e["kind"] == "short_deferred"}
    deferred = switch_deferred | punctuation_deferred | short_deferred
    silence = any(e["kind"] == "silence_only" for e in events)
    masked = {t - 1 for t in row.get("history_intervention", {}).get("masked_turns", [])}
    group = source_group(path, silence)
    marked = [SPK_CHANGE in body for body in bodies]
    full = [b - a == 1_000_000 for a, b in zip(end, end[1:])]
    mixed = any(b - a > 1_001_000 for a, b in zip(end, end[1:]))
    all_wait = all(waits)
    count = Counter(rows=1, turns=n, wait=sum(waits), direct=n-sum(waits), audio_us=end[-1],
                    wait_us=sum(end[i+1]-end[i] for i in range(n) if waits[i]),
                    all_wait=int(all_wait), silence=int(silence), entity=int(any(hints)),
                    hint_turns=sum(hints), mixed=int(mixed), switch_turns=sum(marked),
                    deferred=len(deferred), switch_deferred=len(switch_deferred), short_deferred=len(short_deferred),
                    punctuation_deferred=len(punctuation_deferred), masked=len(masked), history=int(bool(masked)))
    found = {}

    def flag(key, start, stop=None):
        # 同一录音同一问题只进入样本池一次，代表位置取首次。stop 不含。
        count["events." + key] += 1
        found.setdefault(key, (start, start+1 if stop is None else stop))

    if messages[0]["content"] != ENTITY_SPEAKER_DIGITS:
        flag("old_prompt", 0)
    for t in sorted(switch_deferred):
        if not marked[t+1]:
            flag("defer_mismatch", t, t+2)
    if all_wait:
        flag("residual" if group == "去人声" else "silence" if silence else "unmarked_wait", 0, n)
    else:
        analyze_speech(row, bodies, hints, waits, end, full, marked, deferred, masked, count, flag)

    # 冲突检查跳过刻意修改了历史文字的样本。正文的分块、常见句读、空白和换人标记不参与比对。
    key = label = None
    if not masked:
        key = blake2b(f"{path}\0{end[-1]}".encode(), digest_size=16).digest()
        words = "".join(bodies).replace(SPK_CHANGE, "")
        normalized = transcript_key(words)
        label = blake2b(normalized.encode(), digest_size=16).digest() if not all_wait else b""
    return group, count, found, key, label, path


def analyze_speech(row, bodies, hints, waits, end, full, marked, deferred, masked, count, flag):
    n = len(bodies)
    only = [False] * n
    simulate = waits.copy()
    # 与既有清理器共用保守判断，词表、系统指令和 EOS 都不是转录。
    for change in inspect_row(row):
        i = change["turn"] - 1
        if i in masked:
            continue
        text = bodies[i].replace(SPK_CHANGE, " ")
        only[i] = vocal_only(text)
        count["word_hit_turns"] += 1
        if only[i]:
            count["vocal_only_turns"] += 1
        action = change["after"]
        for hit in change["hits"]:
            word = " ".join(hit["word"].casefold().split())
            if len(word) > 16:
                word = word[:16] + "…"
            count["words." + word] += 1
            if hit["remove"]:
                count["suggested." + word] += 1
            if only[i]:
                count["only." + word] += 1
        if action == WAIT:
            flag("pause_to_wait", i)
            # 热词、切换、延迟和有损失屏蔽的录音均不参与模拟。
            if not hints[i] and not marked[i] and i not in deferred and not masked:
                simulate[i] = True
                count["simulated_waits"] += 1
        elif change["before"] != action:
            flag("pause_in_text", i)
        elif only[i]:
            flag("ambiguous", i)
        positions = set()
        for char, kind in vocal_positions(bodies[i], change["prev"]):
            count[f"position.{char}.{kind}"] += 1
            if kind in ("pause_boundary", "particle", "response") and kind not in positions:
                flag(kind, i)
                positions.add(kind)

    long_before = []
    for a, b, duration in wait_runs(waits, end):
        count["wait_runs"] += 1
        if b < n and full[b] and b not in masked:
            text = bodies[b].replace(SPK_CHANGE, " ")
            if len(HAN.findall(text)) >= 20 or len(LATIN_WORD.findall(text)) >= 10:
                flag("burst", a, b+1)
                count["burst_with_switch"] += int(marked[b])
        if duration >= LONG_WAIT_US:
            flag("long_wait", a, b)
            long_before.append((a, b))
            count["long_wait_us"] += duration
            count["long_wait_with_defer"] += int(any(a <= t < b for t in deferred))
            count["long_wait_tail"] += int(b == n)
            if b < n and bodies[b].lstrip().startswith(SPK_CHANGE):
                flag("switch_after_wait", a, b+1)
    if simulate != waits:
        for a, b, duration in wait_runs(simulate, end):
            if duration >= LONG_WAIT_US and not any(a <= start < b for start, _ in long_before):
                flag("new_long_wait", a, b)
    sequence_stats(bodies, waits, full, marked, deferred, masked, only, count, flag)


def sequence_stats(bodies, waits, full, marked, deferred, masked, only, count, flag):
    """同一段内统计异常串。任何切换、混合说话段或历史屏蔽都是边界。"""
    last = ""
    first = initial = repeats = short = 0
    n = len(bodies)
    for i, body in enumerate(bodies):
        if marked[i] or i in masked:
            last = ""
            repeats = short = 0
        if not body or i in masked:
            continue
        parts = body.split(SPK_CHANGE)
        # 复用运行时的词界划分，但这里的三次仅是听审阈值，不改变推理阈值。
        repetitions = [repeated_tail(part, 2, final=True) if len(part) >= 2 else None for part in parts]
        if any(rep and rep[1] >= 3 for rep in repetitions):
            flag("loop", i)
        if marked[i]:
            if any(vocal_only(part) for part in parts[1:]):
                flag("switch_vocal", i)
            if len(parts) != 2 or parts[0].strip():
                continue
        text = parts[-1]
        key = transcript_key(text)
        if repetitions[-1]:
            phrase, copies = repetitions[-1]
            base = transcript_key(phrase)
            if key == base * copies:
                key = base
        if key and key == last:
            repeats += 1
            if repeats == 3:
                flag("repeat", first, i+1)
        else:
            repeats, first = 1, i
        last = key
        if only[i]:
            if short == 0:
                initial = i
            short += 1
            if short == 3:
                flag("streak", initial, i+1)
        else:
            short = 0

        # 同为 1 秒的相邻轮。跳过主动延迟、切换及干预历史，避免拿长 chunk 和短 chunk 对比。
        if (i+1 < n and full[i] and full[i+1] and not marked[i] and not marked[i+1]
                and not masked and i not in deferred and i+1 not in deferred):
            han = len(HAN.findall(text))
            kind = "vocal" if only[i] else "long_han" if han >= 20 else "short_han" if 1 <= han <= 9 else None
            if kind:
                count["next." + kind] += 1
                count["next_wait." + kind] += int(waits[i+1])

        # 严格成对的窗口。触发切换的 DIRECT 不参与两侧统计，避免把出字条件当作“恢复”。
        if 3 <= i < n-3 and not masked and all(full[i-3:i+4]) and sum(marked[i-3:i+4]) == int(marked[i]):
            before = sum(waits[i-3:i])
            after = sum(waits[i+1:i+4])
            clean = not any(t in deferred for t in range(i-3, i+4))
            if clean:
                category = "clean" if marked[i] else "control"
                count["paired_" + category] += 1
                count[category + "_before_wait"] += before
                count[category + "_after_wait"] += after
                if before == 3:
                    count[category + "_before_all"] += 1
                    count[category + "_resume"] += int(after < 3)
            if not marked[i]:
                continue
            flag("boundary", i-3, i+4)
            if before == 3 and after < 3:
                flag("restart", i-3, i+4)
            count["paired_before_wait"] += before
            count["paired_after_wait"] += after
            count["paired_before_only"] += sum(only[i-3:i])
            count["paired_after_only"] += sum(only[i+1:i+4])
            count["paired_before_defer"] += sum(t in deferred for t in range(i-3, i))
            count["paired_after_defer"] += sum(t in deferred for t in range(i+1, i+4))


def sample(pool, limit, seed, key, offset, line, first, stop, detail=""):
    # 基于原始字节位置取最小的 k 个随机优先级，各进程的局部样本可直接合并。
    score = -int.from_bytes(blake2b(f"{seed}/{key}/{offset}".encode(), digest_size=8).digest(), "big")
    heap = pool[key]
    item = (score, offset, line, first, stop, detail)
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


BAD_ROW = (ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError, OverflowError)


def block_lines(path, start, stop):
    """每行归属首字节所在的块，跨块长行只计算一次。"""
    with path.open("rb") as src:
        if start:
            src.seek(start - 1)
            src.readline()
        while src.tell() < stop:
            offset = src.tell()
            raw = src.readline()
            if not raw:
                break
            yield offset, raw


def scan_block(path, start, stop, seed, limit, timing):
    counts, groups = Counter(), defaultdict(Counter)
    samples, labels = defaultdict(list), []
    line, targets = 0, []
    for line, (offset, raw) in enumerate(block_lines(path, start, stop), 1):
        try:
            row = json.loads(raw)
            source, stats, findings, identity, label, audio = evidence(row)
        except BAD_ROW as exc:
            counts["invalid"] += 1
            sample(samples, limit, seed, "invalid", offset, line, 0, 0,
                   f"{type(exc).__name__} {str(exc)[:350]}")
            continue
        if identity is not None:
            labels.append((identity, label, offset, line))
        if timing and "long_wait" in findings:
            targets.append((audio, offset, line))
        for key, (a, b) in findings.items():
            stats["rows." + key] = 1
            sample(samples, limit, seed, key, offset, line, a, b)
        counts.update(stats)
        subset = {k: stats[k] for k in (
            "rows", "direct", "wait", "audio_us", "all_wait", "vocal_only_turns",
            "rows.long_wait", "rows.repeat", "rows.streak", "rows.pause_to_wait", "rows.new_long_wait",
            "rows.switch_after_wait", "rows.burst", "rows.restart", "masked")}
        for group in ("来源/" + source, "热词/" + ("有" if stats["entity"] else "无"),
                      "块长/" + ("含合并块" if stats["mixed"] else "无合并块"),
                      "屏蔽历史/" + ("有" if stats["history"] else "无")):
            groups[group].update(subset)
    return line, counts, groups, samples, labels, targets


def parallel(fn, tasks, workers):
    tasks = iter(tasks)
    if workers <= 1:
        for params in tasks:
            yield fn(*params)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = deque(pool.submit(fn, *params) for params in islice(tasks, 2*workers))
        while jobs:
            yield jobs.popleft().result()
            params = next(tasks, None)
            if params is not None:
                jobs.append(pool.submit(fn, *params))


def scan_blocks(fn, path, size, workers, *args):
    tasks = ((path, start, min(start+BLOCK, size), *args) for start in range(0, size, BLOCK))
    return parallel(fn, tasks, min(workers, (size+BLOCK-1)//BLOCK))


def conflicts(db, counts, samples, limit, seed):
    """只暂存路径区间、正文的短摘要和定位信息，不把全部训练行放入内存。"""
    print("[核对] 按音频路径与结束位置核对冲突标签", flush=True)
    # 覆盖分组查询，避免核对几百万条记录时按随机顺序回表。
    db.execute("CREATE INDEX by_audio ON labels(audio,label)")
    for key, copies, lo, hi in db.execute(
            "SELECT audio, count(*), min(label), max(label) FROM labels GROUP BY audio HAVING count(*)>1"):
        counts["duplicate_groups"] += 1
        counts["duplicate_extra_rows"] += copies-1
        if lo == hi:
            counts["same_text_groups"] += 1
            continue
        kind = "conflict" if not lo else "different_text"
        counts[kind] += 1
        # 取两条能证明冲突的原行，即使同一路径出现三次以上也不会漏掉异类。
        pair = [db.execute("SELECT offset, n FROM labels WHERE audio=? AND label=? LIMIT 1",
                           (key, value)).fetchone() for value in (lo, hi)]
        sample(samples, limit, seed, kind, *pair[0], 0, 1, pair[1])


def scan(path, size, db, args, stage):
    db.execute("CREATE TABLE labels(audio BLOB, label BLOB, offset INTEGER, n INTEGER)")
    db.execute("CREATE TABLE targets(path TEXT, pos INTEGER, n INTEGER)")
    counts, groups, samples = Counter(), defaultdict(Counter), defaultdict(list)
    lines = 0
    started = time.monotonic()
    blocks = scan_blocks(scan_block, path, size, args.workers, args.seed, args.examples, bool(args.timestamps))
    for total, part, buckets, pool, labels, targets in blocks:
        counts.update(part)
        for group, c in buckets.items():
            groups[group].update(c)
        for kind, items in pool.items():
            for _, offset, relative, a, b, detail in items:
                sample(samples, args.examples, args.seed, kind, offset, lines+relative, a, b, detail)
        db.executemany("INSERT INTO labels VALUES(?,?,?,?)", (
            (key, label, offset, lines+t) for key, label, offset, t in labels))
        db.executemany("INSERT INTO targets VALUES(?,?,?)", (
            (audio, offset, lines+t) for audio, offset, t in targets))
        lines += total
        if lines // 50000 != (lines-total) // 50000:
            speed = lines/max(.001, time.monotonic()-started)
            print(f"[扫描] {lines:,} 行，异常 {counts['invalid']:,}，{speed:,.0f} 行/秒", flush=True)
    if not lines:
        raise ValueError("输入文件没有训练行")
    print(f"[扫描完成] {lines:,} 行，有效 {counts['rows']:,}，格式异常 {counts['invalid']:,}", flush=True)
    counts["lines"] = lines
    conflicts(db, counts, samples, args.examples, args.seed)
    if args.timestamps:
        counts["ts.bad_path"] = 0
        with (stage / "wait_windows.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            if counts["rows.long_wait"]:
                check_times(path, db, counts, samples, args, out)
    return counts, groups, samples


def annotation_path(row, root):
    paths = row.get("audios", [row.get("audio")])
    if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str) or not paths[0].strip():
        raise ValueError("无法取得唯一音频路径")
    path = paths[0]
    # 在 Windows 审查服务器的 /data/... 路径也不能擅自加盘符。
    if path.startswith("/") or PureWindowsPath(path).is_absolute():
        return path
    return os.path.abspath(root / path)


def timestamp_block(path, start, stop):
    rows, line = [], 0
    for line, (offset, raw) in enumerate(block_lines(path, start, stop), 1):
        try:
            rows.append((annotation_path(json.loads(raw), path.parent), offset, line))
        except BAD_ROW:
            continue
    return line, rows


def _empty_spans_to_none(record):
    if any(t.get("spans") == [] for t in record["timestamps"]):
        return dict(record, timestamps=[dict(t, spans=None) if t.get("spans") == [] else t
                                        for t in record["timestamps"]])
    return record


def _simple_units(stamps, duration_ms):
    """单人术语等没有完整语义标记的数据。"""
    if any("index" in t for t in stamps):
        stamps = sorted(stamps, key=lambda t: t["index"])
        if [t["index"] for t in stamps] != list(range(1, len(stamps)+1)):
            raise ValueError("时间戳 index 不连续")
    units = []
    for segment in stamps:
        for t in segment.get("spans") or [segment]:
            a, b = t["start_ms"], t["end_ms"]
            if (not all(type(v) in (int, float) and math.isfinite(v) for v in (a, b))
                    or not 0 <= segment["start_ms"] <= a < b <= segment["end_ms"] <= duration_ms
                    or (units and units[-1][0] > a)):
                raise ValueError("时间戳越界或乱序")
            text = t.get("text_plain") or t.get("source_text") or t.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("时间戳缺少正文")
            units.append((a, b, TAG.sub("", text), "span" if segment.get("spans") else "segment"))
    return units


def time_units(row, duration_ms):
    """复用 1 秒重铸的换行和空白处理，保留每项来自子 span 还是整段。"""
    stamps = row["timestamps"]
    if not isinstance(stamps, list) or not stamps:
        raise ValueError("原文件没有有效 timestamps")
    if not ("output" in row and "messages" in row and "audios" in row):
        return _simple_units(stamps, duration_ms)
    source = _empty_spans_to_none(normalize_source_record(row))
    parents = parse_record(source, duration_ms)
    units = span_units(parents, Counter())
    # span_units 将空白并入相邻正文，不产生独立的可提交时间点。
    origins = ["span" if p.children else "segment" for p in parents
               for u in (p.children or (p,)) if not p.children or u.text.strip()]
    if len(units) != len(origins):
        raise ValueError("重铸单元和原标注数量不符")
    return [(u.start_ms, u.end_ms, u.text, origin) for u, origin in zip(units, origins)]


def error_group(exc):
    message = str(exc)
    if "监督" in message:
        return "监督时长或帧数"
    if any(word in message for word in ("interval", "越界", "start_ms", "end_ms")):
        return "时间越界或空区间"
    if any(word in message for word in ("chronological", "乱序", "index", "indices")):
        return "时间或序号顺序"
    if any(word in message for word in ("reference", "transcript", "cover", "正文")):
        return "标注正文或归属不一致"
    return "其他标注结构"


def legacy_comparison(stamp, end, runs):
    """复算旧版失败行及 uncut 原分母，以免将本次新增匹配混入旧版的分布。"""
    try:
        if "output" in stamp and "messages" in stamp and "audios" in stamp:
            parsed = parse_record(_empty_spans_to_none(stamp), end[-1]/1000 + 1, release_on="timed-span")
            units = [(u.start_ms, u.end_ms) for u in parsed if u.text.strip()]
        else:
            units = [(a, b) for a, b, text, _ in time_units(stamp, end[-1]/1000 + 1) if text.strip()]
    except BAD_ROW as exc:
        return error_group(exc), set()
    uncut = set()
    for a, b in runs:
        lo, hi = end[a]/1000, end[b]/1000
        stops = [stop for start, stop in units if start < hi and stop > lo]
        if stops and min(stops) > hi:
            uncut.add(a)
    return None, uncut


def supervised_units(row, stamp, seconds):
    """按原录音检查父段，按实际用于训练的前缀检查有正文的最细单元。"""
    meta = row.get("recast", {})
    supervised = seconds * 1000
    duration = supervised
    opened = any(e["kind"] == "annotation_end" for e in meta.get("events", ()))
    if opened:
        total, used = meta.get("source_frames"), meta.get("supervised_frames")
        if not (type(total) is int and type(used) is int and 0 < used <= total and seconds > 0):
            raise ValueError("缺失或无效的原音频与监督帧数")
        rate = round(used / seconds)
        if rate <= 0 or abs(rate * seconds - used) > 1e-5:
            raise ValueError("监督帧数和音频引用末尾不匹配")
        duration = total * 1000 / rate
    units = time_units(stamp, duration + 1e-6)
    # short-open 可裁掉单独标注的最后一个句号。不能借此忽略越过监督终点的正文。
    if (opened and meta.get("terminal_period_removed") and units
            and units[-1][2].strip() in (".", "。", "．")):
        units.pop()
    if not units or any(stop > supervised + 1e-6 for _, stop, _, _ in units):
        raise ValueError("有效标注超出训练监督区间或缺少正文")
    return units


def wait_coverage(covered, lo, hi):
    """将窗口内的标注取并集，重叠说话不能重复计时。"""
    cursor, total = lo, 0
    for unit in covered:  # time_units 已按开始时间检查顺序
        start, end = max(cursor, unit["start_ms"]), min(hi, unit["end_ms"])
        if start < end:
            total += end - start
            cursor = end
    first = max(lo, covered[0]["start_ms"]) if covered else hi
    return dict(covered_ms=round(total, 3), coverage_pct=round(100*total/(hi-lo), 4),
                leading_unannotated_ms=round(first-lo, 3),
                first_annotation_ms=covered[0]["start_ms"] if covered else None)


def timeline(row):
    seconds = [decode_chunk_ref(v)["end"] for v in row["audios"]]
    end = [0] + [round(t * 1e6) for t in seconds]
    replies = [m["content"] for m in row["messages"][2:2*len(end)-1:2]]
    runs = [(a, b) for a, b, us in wait_runs([r == WAIT for r in replies], end) if us >= LONG_WAIT_US]
    return seconds[-1], end, replies, runs


def timing_findings(row, stamp, grid=None):
    """只把能在实际下一次提交中找到的完整时间戳单元计入可核对延迟。"""
    seconds, end, replies, runs = grid or timeline(row)
    units = supervised_units(row, stamp, seconds)
    texts = transcript_parts(r.removeprefix(DIRECT).replace(SPK_CHANGE, "") if r != WAIT else "" for r in replies)
    raw = transcript_parts(u[2] for u in units)
    aligned = ("history_intervention" not in row and "".join(raw) == "".join(texts))
    positions, cursor = [], 0
    for text in raw:
        positions.append((cursor, cursor + len(text)))
        cursor += len(text)
    results = []
    for a, b in runs:
        lo, hi = end[a]/1000, end[b]/1000
        before = sum(map(len, texts[:a]))
        after = before + (len(texts[b]) if b < len(texts) else 0)
        covered = []
        for (start, stop, text, origin), (left, right) in zip(units, positions):
            if stop <= lo or start >= hi or not text.strip():
                continue
            sent_next = aligned and before <= left < right <= after
            covered.append(dict(start_ms=start, end_ms=stop, text=text, in_next=sent_next, origin=origin))
        detail = dict(text_aligned=aligned, units=covered, **wait_coverage(covered, lo, hi))
        if not covered:
            case = "gap"
        elif all(u["end_ms"] > hi for u in covered):
            case = "uncut"
            # 在这一类中，所有相交单元都跨过右端，标注并集从首个标注延续到等待结束。
            overlap = hi - max(lo, covered[0]["start_ms"])
            detail["shape"] = ("uncut_dense" if overlap*5 >= (hi-lo)*4 else
                               "uncut_late_start" if overlap*5 <= hi-lo else "uncut_partial")
        elif any(u["in_next"] and hi-u["end_ms"] >= 2000 for u in covered):
            case = "late"
        else:
            case = "other"
        results.append((a, b, case, detail))
    return results


def timing_batch(train, sources, batch):
    with ExitStack() as files:
        src = files.enter_context(train.open("rb"))
        streams = [files.enter_context(p.open("rb")) for p in sources]
        result = []
        for line, pos, hits, idx, ts_line, ts_pos in batch:
            src.seek(pos)
            row = json.loads(src.readline())
            grid = timeline(row)
            _, end, replies, runs = grid
            if hits == 1:
                streams[idx].seek(ts_pos)
                stamp = json.loads(streams[idx].readline())
                old_error, old_uncut = legacy_comparison(stamp, end, runs)
                try:
                    windows = timing_findings(row, stamp, grid)
                except BAD_ROW as exc:
                    windows = [(a, b, "timing_error", dict(reason=str(exc)[:300], error=error_group(exc)))
                               for a, b in runs]
            else:
                old_error, old_uncut = None, set()
                idx = ts_line = None
                windows = [(a, b, "missing" if hits == 0 else "ambiguous", {}) for a, b in runs]
            audio = decode_chunk_ref(row["audios"][0])["path"]
            for a, b, key, detail in windows:
                text = replies[b].removeprefix(DIRECT) if b < len(replies) else ""
                detail.update(start_ms=end[a]/1000, end_ms=end[b]/1000, legacy_uncut=a in old_uncut,
                              next_turn=b+1 if text else None,
                              next_chars=len(transcript_key(text.replace(SPK_CHANGE, ""))),
                              next_switch=text.lstrip().startswith(SPK_CHANGE))
            result.append((line, pos, audio, idx, ts_line, old_error, windows))
    return result


def record_windows(result, sources, counts, samples, args, out):
    """一行可能有多段等待。按段写清单，按训练行抽样及统计读取失败原因。"""
    line, pos, audio, idx, ts_line, old_error, windows = result
    if not windows:
        raise ValueError(f"第 {line} 行在复查时找不到长等待，请检查训练文件是否变化")
    failed = windows[0][2] == "timing_error"
    if old_error:
        counts["ts.legacy_error"] += 1
        if not failed:
            counts["ts.recovered"] += 1
            counts["recovered." + old_error] += 1
    if failed:
        counts["ts.timing_error"] += 1
        counts["error." + windows[0][3]["error"]] += 1
        counts["ts.new_error"] += int(not old_error)
    origin = source_group(audio, False)
    seen = set()
    for a, b, key, detail in windows:
        counts["ts.windows"] += 1
        shape = detail.get("shape")
        if detail["legacy_uncut"]:
            counts["ts.legacy_uncut"] += 1
            counts["legacy_uncut." + (shape or key)] += 1
        if key in ("timing_error", "missing", "ambiguous"):
            counts["ts." + key + "_windows"] += 1
        else:
            counts["ts." + key] += 1
            counts["ts.aligned_windows"] += int(detail["text_aligned"])
        units = detail.get("units", [])
        in_next = any(u["in_next"] for u in units)
        if shape:
            counts["ts." + shape] += 1
            counts["ts." + shape + "_in_next"] += int(in_next)
            counts["ts." + shape + "_switch"] += int(detail["next_switch"])
            counts["ts." + shape + "_span"] += int(any(u["origin"] == "span" for u in units))
            counts["ts." + shape + "_us"] += round(1000*(detail["end_ms"]-detail["start_ms"]))
            counts[f"source.{origin}.{shape}"] += 1
        # 缺标/歧义不填假时间戳。完整文本只进入少量听审样本。
        entry = dict(train_line=line, audio=audio, source=origin, first_turn=a+1, last_turn=b,
                     timestamp_source=idx, timestamp_line=ts_line, case=key,
                     **{k: v for k, v in detail.items() if k != "units"})
        if units:
            entry.update(unit_count=len(units), first_unit_origin=units[0]["origin"],
                         first_unit_end_ms=units[0]["end_ms"], in_next=in_next)
        if old_error:
            entry["legacy_error"] = old_error
        out.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        kinds = [k for k in (key, shape) if k in TIMING_ISSUES]
        if old_error and not failed:
            kinds.append("timing_recovered")
        if not kinds:
            continue
        detail.update(timestamp_file=str(sources[idx]), timestamp_line=ts_line)
        if old_error:
            detail["legacy_error"] = old_error
        for kind in kinds:
            if kind not in seen:
                seen.add(kind)
                counts["rows." + kind] += 1
                sample(samples, args.examples, args.seed, kind, pos, line, a, b, detail)


def check_times(train, db, counts, samples, args, out):
    sources = [p.resolve(strict=True) for p in args.timestamps]
    before = [p.stat() for p in sources]
    db.execute("CREATE TABLE stamps(path TEXT PRIMARY KEY, hits INTEGER DEFAULT 0, idx, n, pos) WITHOUT ROWID")
    db.execute("INSERT OR IGNORE INTO stamps(path) SELECT path FROM targets")
    for idx, path in enumerate(sources):
        print(f"[时间戳] 按完整音频路径查找 {path}", flush=True)
        lines = 0
        for n, records in scan_blocks(timestamp_block, path, before[idx].st_size, args.workers):
            db.executemany("UPDATE stamps SET hits=hits+1, idx=?, n=?, pos=? WHERE path=?",
                           ((idx, lines+t, offset, key) for key, offset, t in records))
            counts["ts.bad_path"] += n-len(records)
            lines += n
            if lines // 100000 != (lines-n) // 100000:
                print(f"[时间戳] 已扫描 {lines:,} 行", flush=True)
    for hits, total in db.execute("SELECT hits,count(*) FROM targets JOIN stamps USING(path) GROUP BY hits"):
        counts["ts." + ("missing" if hits == 0 else "matched" if hits == 1 else "ambiguous")] += total
    # 未匹配、歧义和解析失败也要逐段计入，避免遗漏一个训练行中的第二段长等待。
    records = db.execute("SELECT t.n,t.pos,s.hits,s.idx,s.n,s.pos FROM targets t JOIN stamps s USING(path) "
                         "ORDER BY t.rowid")
    batches = iter(lambda: list(islice(records, 128)), [])
    jobs = ((train, sources, batch) for batch in batches)
    print(f"[时间戳] 唯一匹配 {counts['ts.matched']:,} 行，开始核对标注与提交时间", flush=True)
    total, done = counts["rows.long_wait"], 0
    for batch in parallel(timing_batch, jobs, min(args.workers, (total+127)//128)):
        for result in batch:
            record_windows(result, sources, counts, samples, args, out)
        done += len(batch)
        if done // 50000 != (done-len(batch)) // 50000 or done == total:
            print(f"[核对] {done:,}/{total:,} 行，共 {counts['ts.windows']:,} 段，"
                  f"旧版失败现可读取 {counts['ts.recovered']:,} 行，仍需核查 {counts['ts.timing_error']:,} 行",
                  flush=True)
    categories = ("gap", "uncut", "late", "other", "timing_error_windows", "missing_windows", "ambiguous_windows")
    if (done != total or counts["ts.windows"] != counts["events.long_wait"]
            or sum(counts["ts."+k] for k in categories) != counts["ts.windows"]
            or sum(counts["ts."+k] for k in WAIT_SHAPES) != counts["ts.uncut"]):
        raise ValueError("长等待行数、段数或标注分类未对齐，已停止发布本次报告")
    for old, path in zip(before, sources):
        current = path.stat()
        if not os.path.samestat(old, current) or (old.st_size, old.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise ValueError(f"时间戳文件在扫描期间发生变化 {path}")


def context(row, a, b, *, full_wait=False):
    """长等待专项抽查保留整个等待和下一轮。其余片段最长约 30 秒。"""
    refs = [decode_chunk_ref(r) for r in row["audios"]]
    replies = [row["messages"][2*i+2]["content"] for i in range(len(refs))]
    left = a
    while left and replies[left-1] == WAIT:
        left -= 1
    left = max(0, left-1)
    right = min(len(refs), b+1)
    while right < len(refs) and replies[right-1] == WAIT:
        right += 1
    # 长等待重点看恢复位置。静音/残差另行选起点，以听到最容易残留人声的开头。
    focus = a if all(t == WAIT for t in replies) else b-1
    while not full_wait and left < focus and refs[focus]["end"] - refs[left]["start"] > 20:
        left += 1
    while right > focus+1 and refs[right-1]["end"] - refs[focus]["end"] > 10:
        right -= 1
    turns = []
    events = defaultdict(list)
    for event in row.get("recast", {}).get("events", []):
        events[event["turn"]].append(event["kind"])
    for i in range(left, right):
        user = row["messages"][2*i+1]["content"]
        turn = dict(turn=i+1, start=refs[i]["start"], end=refs[i]["end"], reply=replies[i],
                    focus=a <= i < b)
        if user != "<audio>":
            turn["hint"] = user.removesuffix("\n<audio>")
        if i+1 in row.get("history_intervention", {}).get("masked_turns", []):
            turn["history_intervention"] = True
        if i+1 in events:
            turn["events"] = events[i+1]
        turns.append(turn)
    return dict(audio=refs[0]["path"], turns=turns, first_turn=a+1, last_turn=b,
                interval_s=[refs[a]["start"], refs[b-1]["end"]],
                context_s=[refs[left]["start"], refs[right-1]["end"]])


def save_clip(item, folder, basename):
    import soundfile as sf
    begin, end = item["context_s"]
    with sf.SoundFile(item["audio"]) as wav:
        rate = wav.samplerate
        a, b = round(begin*rate), round(end*rate)
        if not 0 <= a < b <= len(wav):
            raise ValueError("听审区间超出音频范围")
        wav.seek(a)
        audio = wav.read(b-a, dtype="float32")
        if len(audio) != b-a:
            raise ValueError("音频截断")
    dest = folder / "clips" / (basename + ".wav")
    dest.parent.mkdir(exist_ok=True)
    sf.write(dest, audio, rate, subtype="PCM_16")
    item["clip"] = dest.relative_to(folder).as_posix()


def extract(path, folder, samples, clips):
    items = []
    with path.open("rb") as src:
        for kind in ISSUES:
            for _, pos, line, a, b, detail in sorted(samples.get(kind, ()), reverse=True):
                item = dict(issue=kind, line=line, byte_offset=pos)
                items.append(item)
                if kind == "invalid":
                    item["error"] = detail
                    continue
                src.seek(pos)
                row = json.loads(src.readline())
                item.update(context(row, a, b, full_wait=kind in TIMING_ISSUES or kind == "long_wait"))
                if isinstance(detail, dict):
                    item["timing"] = detail
                if kind in ("conflict", "different_text"):
                    other, number = detail
                    src.seek(other)
                    compare = json.loads(src.readline())
                    item["other_line"] = number
                    item["transcripts"] = [
                        "".join(m["content"].removeprefix(DIRECT) for m in rec["messages"][2::2]
                                if m["content"] != WAIT) or WAIT for rec in (row, compare)]
                if kind in ("pause_in_text", "pause_to_wait", "ambiguous", "new_long_wait", "particle",
                            "pause_boundary", "response"):
                    item["fillers"] = [edit for edit in inspect_row(row) if a < edit["turn"] <= b]
                if clips:
                    try:
                        save_clip(item, folder, f"{kind}-{line}")
                    except (ValueError, RuntimeError, OSError, ImportError) as exc:
                        item["clip_error"] = str(exc)[:350]
    return items


def pct(x, n):
    return f"{100*x/n:.2f}%" if n else "—"


def fraction(x, n):
    return f"{x:,}/{n:,} ({pct(x, n)})" if n else "—"


def issue_count(c, key):
    if key in ("conflict", "different_text", "invalid"):
        return c[key]
    return c["rows." + key]


def timing_report(c):
    checked = sum(c["ts."+k] for k in ("gap", "uncut", "late", "other"))
    old = c["ts.legacy_uncut"]
    changed = old - sum(c["legacy_uncut."+k] for k in WAIT_SHAPES)
    parts = [
        "", "## 长等待与时间戳对照", "",
        f"有正文的录音中，{c['rows.long_wait']:,} 行出现了 {c['ts.windows']:,} 段长等待。"
        f"按路径唯一匹配 {c['ts.matched']:,} 行，未匹配 {c['ts.missing']:,} 行，有歧义 {c['ts.ambiguous']:,} 行。"
        f"提供的时间戳文件中有 {c['ts.bad_path']:,} 行无法提取路径。",
        "", "### 同一批数据用两版规则复查", "",
        f"旧版读取失败 {c['ts.legacy_error']:,} 行，其中新版能读取 {c['ts.recovered']:,} 行。"
        f"新版读取失败 {c['ts.timing_error']:,} 行，其中新增失败 {c['ts.new_error']:,} 行。"
        "新版沿用重铸的换行和空白处理。开放尾部按原录音时长核对父段，再检查实际训练范围内的正文。",
    ]
    for prefix, title in (("recovered.", "新版能读取的行按旧报错分组"), ("error.", "新版失败的行按原因分组")):
        reasons = [f"{key[len(prefix):]} {c[key]:,} 行" for key in sorted(c) if key.startswith(prefix)]
        if reasons:
            parts.extend(["", title + "，" + "，".join(reasons) + "。"])
    parts.extend([
        "", f"共核对 {fraction(checked, c['ts.windows'])} 段，其中整条正文能对齐 {c['ts.aligned_windows']:,} 段。"
        f"未匹配 {c['ts.missing_windows']:,} 段，路径有歧义 {c['ts.ambiguous_windows']:,} 段，"
        f"标注读取失败 {c['ts.timing_error_windows']:,} 段。每段均可在 `wait_windows.jsonl` 中查到。",
        "", "| 可核对的标注与 WAIT 的关系 | 段数 |", "|---|---:|",
        f"| 没有重叠的标注 | {c['ts.gap']:,} |",
        f"| 有标注覆盖，但均未结束 | {c['ts.uncut']:,} |",
        f"| 内容可在下一轮核对，至 WAIT 结束已积压至少 2 秒 | {c['ts.late']:,} |",
        f"| 已有标注结束，但不满足上述积压条件或正文无法对齐 | {c['ts.other']:,} |",
        "", "### 哪些等待值得优先听", "",
        "只细分所有相交标注都跨过 WAIT 结束点的等待。以 5 秒为例，"
        "若第 0 秒起就有一段标注横跨这 5 秒，先听能否在句中切开。若第 4.9 秒才有标注，先听前 4.9 秒是否漏标。"
        "覆盖率按相交时长去重，标注覆盖不等于一直有人说话，空档也不能证明静音。",
        "", "| 分组 | 旧版同一批等待中的占比 | 新版段数 | 等待小时 | 含子 span | 下一轮可定位到相交正文 | 下一轮以切换标记开头 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key, title in WAIT_SHAPES.items():
        root = "ts." + key
        parts.append(f"| {title} | {fraction(c['legacy_uncut.'+key], old)} | {c[root]:,} | "
                     f"{c[root+'_us']/3.6e9:,.2f} | {c[root+'_span']:,} | {c[root+'_in_next']:,} | {c[root+'_switch']:,} |")
    parts.extend([
        "", f"第二列以旧版的 {old:,} 段为分母，有 {changed:,} 段在新版转入其他分类或核对失败。"
        f"其余列统计新版全部 {c['ts.uncut']:,} 段，包括新读到的标注。"
        "后面三项可重叠。优先在 `review.html` 听覆盖至少 80% 的组，再听覆盖至多 20% 的组做对照。",
    ])
    origins = sorted({k.split(".")[1] for k in c if k.startswith("source.")})
    if origins:
        parts.extend(["", "| 录音来源 | 覆盖至少 80% | 中间组 | 覆盖至多 20% |", "|---|---:|---:|---:|"])
        for origin in origins:
            values = [f"{c['source.'+origin+'.'+k]:,}" for k in WAIT_SHAPES]
            parts.append(f"| {origin} | " + " | ".join(values) + " |")
    return parts


def report(c, groups, clips, partial):
    speech = c["rows"]-c["all_wait"]
    paired = c["events.boundary"]
    parts = [
        "# 流式 ASR 训练集审查" + ("（仅扫描文件前部）" if partial else ""),
        "",
        f"读取 {c['lines']:,} 行，有效 {c['rows']:,} 行，格式异常 {c['invalid']:,} 行。"
        f"覆盖 {c['audio_us']/3.6e9:,.2f} 小时，含热词 {c['entity']:,} 行，含混合长块 {c['mixed']:,} 行。",
        f"含屏蔽历史 {c['history']:,} 行，屏蔽 {c['masked']:,} 个 DIRECT。屏蔽轮不分析口水词，含屏蔽的整行不做正文冲突比较。",
        f"共 {c['turns']:,} 个音频轮，DIRECT {c['direct']:,}，WAIT {c['wait']:,}。"
        f"按轮计 WAIT 占 {pct(c['wait'], c['turns'])}，按真实时长计占 {pct(c['wait_us'], c['audio_us'])}。",
        f"全 WAIT {c['all_wait']:,} 行，其中 {c['silence']:,} 行带静音标记。"
        f"有正文 {speech:,} 行，其中长等待占 {fraction(c['rows.long_wait'], speech)}。",
        "",
        "## 先做哪几件事", "",
        f"1. 查相互冲突的监督。同一音频区间既有全 WAIT 又有正文 {c['conflict']:,} 组，"
        f"正文不一致 {c['different_text']:,} 组。先核对路径和原音，再决定保留哪条。"
        f"另有 {c['same_text_groups']:,} 组正文相同，可能是不同分块或热词版本。",
        f"2. 听审犹豫音。按现有规则，带正文可尝试局部清理 {c['events.pause_in_text']:,} 轮，"
        f"整轮可能改 WAIT {c['events.pause_to_wait']:,} 轮。"
        f"排除带热词、延迟和切换等保护轮后，模拟改 WAIT {c['simulated_waits']:,} 轮，"
        f"新增 {c['events.new_long_wait']:,} 段原先未达 5 秒的等待，涉及 {c['rows.new_long_wait']:,} 行。",
        f"3. 查连续异常。同段连续相同短语 {c['rows.repeat']:,} 行，连续短语气词 {c['rows.streak']:,} 行。"
        "把这类片段与正常切换片段一起回放，确认是否存在错标或漏标。",
        f"4. 查集中出字。至少一轮 WAIT 后，在一个完整 1 秒轮提交至少 20 个汉字或 10 个英文模式单词的有 "
        f"{c['events.burst']:,} 次，含切换 {c['burst_with_switch']:,} 次。",
        "",
        "## 词频与使用场景", "",
        "按说话段统计位置。“啊啊”连续发音算一次。每次出现只归到以下一类，问句以问号为准。",
        "", "| 字 | 问句后单独回应候选 | 其他独立短音 | 停顿后接正文 | 紧贴正文末尾 | 其他 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for char in ZH_VOCALS:
        cells = [f"{c[f'position.{char}.{kind}']:,}" for kind in ("response", "only", "pause_boundary", "particle", "other")]
        parts.append(f"| {char} | " + " | ".join(cells) + " |")
    parts.extend([
        "", "“好啊”保留语气，“你同意吗？嗯。”优先保留应答，“啊，接下来”先回听。下表保留原词形，按次数排名。", "",
        "| 表面词形 | 出现次数 | 仅短语气词轮中的次数 | 原规则建议去掉的次数 |",
        "|---|---:|---:|---:|",
    ])
    words = Counter({key[6:]: v for key, v in c.items() if key.startswith("words.")})
    for word, value in words.most_common(25):
        parts.append(f"| {word} | {value:,} | {c['only.'+word]:,} | {c['suggested.'+word]:,} |")
    parts.extend([
        "", "这些词形可能有实际含义，例如“好啊”、德语 um、英文 like。词频不等同于错误次数。"
        "原清理规则仅按文本和上下文试算，没有使用逐轮语种表，未改动原文件。",
        "", "## 连续输出与切换", "",
        "仅比较相邻两个完整 1 秒轮，跳过切换、主动延迟以及带历史损失屏蔽的录音。",
        "", "| 前一轮 DIRECT | 下一轮 WAIT / 可比较次数 |", "|---|---:|"])
    for name, label in (("short_han", "含 1～9 个汉字"), ("long_han", "含至少 20 个汉字"), ("vocal", "只有短语气词")):
        parts.append(f"| {label} | {fraction(c['next_wait.'+name], c['next.'+name])} |")
    parts.extend([
        "", f"找到 {paired:,} 处可比的轮首切换。只看前后各 3 个完整 1 秒轮，排除切换当轮及附近还有切换的样本。",
        "", "| 位置 | WAIT / 总轮次 | 短语气词轮 / 总轮次 | 主动延迟事件 |", "|---|---:|---:|---:|"])
    for side, label in (("before", "切换前"), ("after", "切换后")):
        parts.append(f"| {label} | {fraction(c['paired_'+side+'_wait'], 3*paired)} | "
                     f"{fraction(c['paired_'+side+'_only'], 3*paired)} | {c['paired_'+side+'_defer']:,} |")
    parts.extend([
        "", f"换语种延迟 {c['switch_deferred']:,} 次，短片段延迟 {c['short_deferred']:,} 次，"
        f"标点延迟 {c['punctuation_deferred']:,} 次。"
        "排除已记录延迟，用同样长度的普通 DIRECT 作对照。最后一列只看前三秒都是 WAIT 的位置。",
        "", "| 窗口中心 | 处数 | 前 3 秒 WAIT 占比 | 后 3 秒 WAIT 占比 | 前 3 秒全 WAIT 后，后 3 秒又出字 |",
        "|---|---:|---:|---:|---:|"])
    for key, label in (("clean", "带切换标记的 DIRECT"), ("control", "同段普通 DIRECT")):
        n = c["paired_" + key]
        parts.append(f"| {label} | {n:,} | {pct(c[key+'_before_wait'], 3*n)} | "
                     f"{pct(c[key+'_after_wait'], 3*n)} | {fraction(c[key+'_resume'], c[key+'_before_all'])} |")
    parts.extend([
        "", f"有正文录音中共 {c['events.long_wait']:,} 段长等待，"
        f"其中 {c['long_wait_tail']:,} 段在末尾，{c['long_wait_with_defer']:,} 段包含主动延迟，"
        f"{c['events.switch_after_wait']:,} 段后首个 DIRECT 以切换标记开头。三项可重叠。",
        "切换标记既可能代表换人，也可能代表换语种。主动延迟会改变切换前的 WAIT 比例。"
        "这里只能看训练目标的分布，不能由此推断模型错误率、是否翻译或 KV 缓存故障。",
    ])
    if not c["rows.long_wait"]:
        parts.extend(["", "有正文的录音中未发现持续至少 5 秒的 WAIT，无需对照长等待时间戳。"])
    elif "ts.bad_path" in c:
        parts.extend(timing_report(c))
    else:
        parts.extend(["", "本次未核对原始时间戳。有需要时用 --timestamps 指定原始标注文件。"])
    parts.extend([
        "", "## 按来源和处理方式定位", "",
        "| 分组 | 录音行 | 全 WAIT 行 | 有正文行中的长等待 | 短语气词轮 / 未屏蔽 DIRECT | 同段重复行 | 集中出字行 | 长等待后切换行 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, g in sorted(groups.items()):
        parts.append(f"| {name} | {g['rows']:,} | {g['all_wait']:,} | "
                     f"{fraction(g['rows.long_wait'], g['rows']-g['all_wait'])} | "
                     f"{fraction(g['vocal_only_turns'], g['direct']-g['masked'])} | {g['rows.repeat']:,} | "
                     f"{g['rows.burst']:,} | {g['rows.switch_after_wait']:,} |")
    parts.extend(["", "来源按路径或静音标记估计。来源、热词、块长、屏蔽历史是不同维度，不能跨维度相加。",
                  "", "## 抽查清单", "", "| 检查项 | 命中 | 建议 |", "|---|---:|---|"])
    for key, (name, advice) in ISSUES.items():
        if key in TIMING_ISSUES and "ts.bad_path" not in c:
            continue
        unit = "组" if key in ("conflict", "different_text") else "行"
        parts.append(f"| {name} | {issue_count(c,key):,} {unit} | {advice} |")
    parts.extend(["", "同一行可命中多项。打开 review.html 逐条核对。"
                  f"本地音频片段 {clips['saved']:,} 个，读取失败 {clips['failed']:,} 个。",
                  "音频时长不计补零和 EOS。此报告只检查最终 SFT 标签，未验证所有源文件的音质和转录准确性。"])
    return "\n".join(parts) + "\n"


def listening_page(items, counts, partial, path):
    # 所有用户文本都转义，页面只引用本地片段，无外部请求。
    page = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>流式 ASR · 听审</title>
<style>
*{box-sizing:border-box}
body{max-width:960px;margin:auto;padding:20px;color:#183348;background:#f4f7f8;font:16px/1.6 system-ui,sans-serif}
details{margin:12px 0;padding:12px 18px;background:white;border:1px solid #d5e1e5;border-radius:10px}
summary{cursor:pointer;font-weight:650}article{border-top:1px solid #d5e1e5;margin-top:14px;padding:12px 0}
p{margin:.35em 0}small{color:#435b6d}audio{display:block;margin:10px 0;width:min(100%,540px)}
table{border-collapse:collapse;width:100%}td{border-bottom:1px solid #e5ecee;padding:5px;vertical-align:top}
td:first-child{white-space:nowrap}td:last-child{white-space:pre-wrap}article{overflow-wrap:anywhere}
.focus{background:#fff1cc}b{color:#805110}h1{font-size:24px;margin:0}
button,input,select{font:inherit;color:inherit;border:1px solid #a2b6be;border-radius:6px;padding:6px 10px;max-width:100%}
button{background:#075f56;color:white;cursor:pointer}button:disabled{opacity:.55;cursor:default}
nav,section{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
nav{position:sticky;top:0;padding:10px 0;background:#f4f7f8;justify-content:space-between;z-index:1}
section{margin:12px 0}input{flex:1 1 190px}a{color:#00675c}
@media(max-width:550px){body{padding:12px}details{padding:10px}td:first-child{white-space:normal;min-width:35%}}
</style><h1>训练数据听审</h1>"""]
    page.append(f"<p>{'部分扫描' if partial else '已扫描'} {counts['lines']:,} 行 · 有正文 "
                f"{counts['rows']-counts['all_wait']:,} 行 · 全 WAIT {counts['all_wait']:,} 行 · "
                f"格式异常 {counts['invalid']:,} 行　<a href='report.md'>查看详细报告</a></p>")
    page.append("""<p>展开分组，黄色为关注轮，秒数以原音频为准。等待后出字可能包含前面几轮说的话。</p>
<small>同一行可出现在多个组。选择判断后请在刷新前导出结论，原训练数据保持不变。</small>
<nav><output>已标记 0 例</output><button disabled>导出结论 JSONL</button></nav>""")
    page.append(f'<main data-train="{escape(str(path))}">')
    for kind, (title, advice) in ISSUES.items():
        rows = [item for item in items if item["issue"] == kind]
        if not rows:
            continue
        unit = "组" if kind in ("conflict", "different_text") else "行"
        page.append(f"<details><summary>{title} · {issue_count(counts,kind):,} {unit} · 抽查 {len(rows)} 例</summary>"
                    f"<p>{advice}</p>")
        for item in rows:
            data = {k: item[k] for k in ("issue", "line", "other_line", "byte_offset", "audio",
                                          "first_turn", "last_turn", "interval_s", "clip") if k in item}
            page.append(f'<article data-case="{escape(json.dumps(data, ensure_ascii=False))}">'
                        f"<strong>训练行 {item['line']:,}</strong>")
            if "error" in item:
                page.append(f"<p>{escape(item['error'])}</p>" + REVIEW_CONTROLS)
                continue
            start, end = item["interval_s"]
            page.append(f" · 第 {item['first_turn']}～{item['last_turn']} 轮 · {start:g}～{end:g} 秒"
                        f"<p><small>{escape(item['audio'])}</small></p>")
            if "clip" in item:
                page.append(f"<audio controls preload='none' src='{item['clip']}'></audio>"
                            f"<small>播放器 0 秒对应原音频 {item['context_s'][0]:g} 秒</small>")
            elif "clip_error" in item:
                page.append(f"<p>片段读取失败 {escape(item['clip_error'])}</p>")
            if "other_line" in item:
                for line, text in zip((item["line"], item["other_line"]), item["transcripts"]):
                    page.append(f"<p>第 {line} 行　{escape(text)}</p>")
            page.append("<table>")
            for t in item["turns"]:
                css = "focus" if t["focus"] else ""
                note = "<small>含历史干预</small> " if t.get("history_intervention") else ""
                if "switch_deferred" in t.get("events", ()):
                    note += "<small>换语种延迟</small> "
                if "punctuation_deferred" in t.get("events", ()):
                    note += "<small>标点延迟</small> "
                if "short_deferred" in t.get("events", ()):
                    note += "<small>短片段延迟</small> "
                if t.get("hint"):
                    note += "<small>" + escape(t["hint"]) + "</small><br>"
                page.append(f"<tr class='{css}'><td>#{t['turn']}　{t['start']:g}～{t['end']:g}s</td>"
                            f"<td>{note}{escape(t['reply'])}</td></tr>")
            page.append("</table>")
            if "timing" in item:
                timing = item["timing"]
                page.append(f"<p>时间戳第 {timing['timestamp_line']} 行　<small>{escape(timing['timestamp_file'])}</small></p>")
                if "reason" in timing:
                    page.append(f"<p>{escape(timing['reason'])}</p>")
                if "legacy_error" in timing:
                    page.append(f"<p>旧版报错类别　{escape(timing['legacy_error'])}</p>")
                if "covered_ms" in timing:
                    following = (f"第 {timing['next_turn']} 轮提交 {timing['next_chars']} 个归一化字符"
                                 if timing["next_turn"] else "等待持续到录音末尾")
                    aligned = "整条正文已对齐" if timing["text_aligned"] else "整条正文无法确认对齐"
                    page.append(f"<p><b>标注覆盖 {timing['covered_ms']/1000:g} 秒（{timing['coverage_pct']:g}%）</b>"
                                f"　开头未覆盖 {timing['leading_unannotated_ms']/1000:g} 秒　{following}　{aligned}</p>")
                for u in timing.get("units", ()):
                    clue = " · 下一轮提交" if u["in_next"] else ""
                    origin = "子 span" if u["origin"] == "span" else "整段"
                    page.append(f"<p>{origin}　{u['start_ms']/1000:g}～{u['end_ms']/1000:g}s　{escape(u['text'])}{clue}</p>")
            for edit in item.get("fillers", ()):
                reasons = "，".join(dict.fromkeys(h["reason"] for h in edit["hits"]))
                page.append(f"<p><small>第 {edit['turn']} 轮 · {escape(reasons)}</small></p>")
                if edit["before"] != edit["after"]:
                    page.append(f"<b>旧规则试算　{escape(edit['after'])}</b>")
            page.append(REVIEW_CONTROLS)
        page.append("</details>")
    return "\n".join(page) + REVIEW_SCRIPT


REVIEW_CONTROLS = """<section>
<select aria-label="判断"><option value="">待判断</option><option>按原样保留</option>
<option>保留有效应答</option><option>局部清理犹豫音</option><option>重做切分或时间戳</option>
<option>检查错字或漏标</option><option>核对静音标签</option><option>核对数据版本</option><option>其他</option></select>
<input aria-label="听审备注" placeholder="可选备注"></section></article>"""

REVIEW_SCRIPT = r"""</main><script>
const root = document.querySelector('main');
const exportButton = document.querySelector('button');
const articles = Array.from(root.querySelectorAll('article'));
const marked = () => articles.filter(article => article.querySelector('select').value);
root.addEventListener('change', () => {
  const count = marked().length;
  document.querySelector('output').textContent = '已标记 ' + count + ' 例';
  exportButton.disabled = count === 0;
});
exportButton.addEventListener('click', () => {
  const rows = marked().map(article => JSON.stringify({
    train: root.dataset.train, ...JSON.parse(article.dataset.case),
    verdict: article.querySelector('select').value, note: article.querySelector('input').value
  }));
  const file = new Blob([rows.join('\n') + '\n'], {type:'application/x-ndjson'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(file);
  link.download = 'sft-review.jsonl';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
});
</script></html>
"""


def run(args):
    path = args.train.resolve(strict=True)
    for source in args.timestamps:
        if not source.is_file() or source.samefile(path):
            raise ValueError(f"需要独立存在的原始时间戳文件 {source}")
    folder = (args.output_dir or path.with_suffix(".quality")).resolve()
    if folder.exists():
        raise ValueError(f"请指定新的报告目录，已存在 {folder}")
    if args.workers < 1 or args.workers > 32 or not 1 <= args.examples <= 100 or args.limit < 0:
        raise ValueError("进程 1～32，每类样本 1～100，行数限制不得为负")
    before = path.stat()
    size = before.st_size
    if args.limit:
        with path.open("rb") as stream:
            for _ in islice(stream, args.limit):
                pass
            size = stream.tell()
    partial = size < before.st_size
    folder.parent.mkdir(parents=True, exist_ok=True)
    print(f"[开始] {path}，{size/2**30:.2f} GiB，最多 {args.workers} 进程", flush=True)
    with TemporaryDirectory(prefix=".sft-audit-", dir=folder.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        with closing(sqlite3.connect(Path(tmp) / "index.sqlite")) as db:
            counts, groups, pool = scan(path, size, db, args, stage)
        items = extract(path, stage, pool, args.clips)
        after = path.stat()
        if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("扫描期间输入文件已变化，请使用完整训练文件重跑")
        clips = dict(requested=args.clips, saved=sum("clip" in i for i in items),
                     failed=sum("clip_error" in i for i in items))
        checks = {key: dict(title=title, hits=issue_count(counts, key),
                            unit="组" if key in ("conflict", "different_text") else "行",
                            examples=len(pool.get(key, ())), suggestion=advice)
                  for key, (title, advice) in ISSUES.items()
                  if key not in TIMING_ISSUES or args.timestamps}
        summary = dict(train=str(path), bytes_scanned=size, partial=partial, seed=args.seed,
                       timestamps=[str(p.resolve()) for p in args.timestamps],
                       examples_per_issue=args.examples, counts=counts, groups=groups, checks=checks, clips=clips)
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
                                            + "\n", encoding="utf-8")
        (stage / "report.md").write_text(report(counts, groups, clips, partial), encoding="utf-8")
        (stage / "examples.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items),
                                              encoding="utf-8")
        (stage / "review.html").write_text(listening_page(items, counts, partial, path), encoding="utf-8")
        stage.rename(folder)
    print(f"[完成] {folder / 'report.md'}，抽查 {len(items):,} 例，片段 {clips['saved']} 个，失败 {clips['failed']} 个")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("train", type=Path, help="最终训练集 train.jsonl")
    parser.add_argument("--timestamps", type=Path, action="append", default=[],
                        help="可选，对照原始 timestamps 文件检查长 WAIT。主集与术语集可分别指定一次")
    parser.add_argument("--output-dir", type=Path, help="新目录，默认输入文件旁的 train.quality")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--examples", type=int, default=10, help="每类最多抽查的不同录音行数，默认 10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="只看文件开头 N 行，默认全量")
    parser.add_argument("--clips", action="store_true", help="仅对抽中的样本读取原音频并导出本地 WAV，需 soundfile")
    try:
        run(parser.parse_args())
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
