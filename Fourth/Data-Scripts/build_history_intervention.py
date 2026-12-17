#!/usr/bin/env python3
"""将成功译文按原始训练行号写入等行数的新 SFT 数据，供 Fourth 训练模板屏蔽译文正文。

在仓库根目录执行 python3 Fourth/Data-Scripts/build_history_intervention.py TRAIN TRANSLATED OUTPUT --workers 32
自动核对三类干预计划或旧单轮对齐计划。Token 干预还需 --asr-tokenizer 指向 ASR 训练模型目录。
输入必须是规划翻译时的完整训练集，不能用 sampled_train.jsonl 或重新洗牌后的文件。
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.history_intervention import V3_TURN_LIMITS
from fourth_asr.protocol import DIRECT, SPK_CHANGE
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.token_exchange import exchange_token, load_tokenizer


# 与 translate_pipeline.py 使用同一份训练集。原始 JSONL、音频、翻译结果都不会被覆盖。
TRAIN_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/1214/train.jsonl")
TRANSLATED_JSONL = TRAIN_JSONL.parent / "aligned_history_15pct/vllm_translations/translated.jsonl"
OUTPUT_JSONL = TRAIN_JSONL.parent / "aligned_history_15pct/sft/train.intervention.jsonl"
WORKERS = 32
BATCH_BYTES = 2 * 1024 * 1024
LANGUAGES = frozenset("zh en ko ja ru fr de it es pt ar th".split())


def translation_rows(stream, *, legacy=False):
    """合并结果按 train_line 递增，超时和失败留下的间断无需补齐。"""
    last_line = last_id = 0
    for number, raw in enumerate(stream, 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError("需要 JSON 对象")
            if legacy and item.get("version") == 3:
                raise ValueError("三类干预需要核对完整计划，请移除 --legacy-plan")
            line = item.get("train_line")
            if type(line) is not int or line <= last_line:
                raise ValueError("train_line 必须为严格递增的正整数，不能重复或乱序")
            last_line = line
            if "sample_id" in item:
                idx = item["sample_id"]
                if type(idx) is not int or idx <= last_id:
                    raise ValueError("sample_id 必须严格递增")
                last_id = idx
        except ValueError as exc:
            raise ValueError(f"译文文件第 {number} 行: {exc}") from exc
        yield item
    if not last_line:
        raise ValueError("译文文件中没有成功记录")


def checked_translations(stream, plan, manifest):
    """核对新计划的每一条成功记录。允许漏掉失败编号，禁止按旧行号拼接或篡改计划。"""
    version = manifest["inputs"]["version"]
    if version not in (2, 3):
        raise ValueError("需要新版单轮对齐计划或三类干预计划")
    records = translation_rows(stream)
    current = next(records)
    checksum = hashlib.sha256()
    count = 0
    with plan.open("rb") as f:
        for count, raw in enumerate(f, 1):
            checksum.update(raw)
            if not current:
                continue
            sample = current.get("sample_id")
            if type(sample) is not int or sample < count:
                raise ValueError("新版译文必须带按顺序排列的 sample_id")
            if sample == count:
                if version == 3 and (current.get("version") != 3 or "alignment" in current):
                    raise ValueError(f"三类干预版本不匹配，sample_id={sample}")
                if version == 2 and (not isinstance(current.get("alignment"), dict)
                                     or current["alignment"].get("version") != 2 or "version" in current):
                    raise ValueError(f"缺少单轮对齐信息，sample_id={sample}")
                if {k: v for k, v in current.items() if k != "translations"} != json.loads(raw):
                    raise ValueError(f"译文与新计划不符，sample_id={sample}，请核对翻译目录")
                yield current
                current = next(records, None)
    if current or count != manifest["selected"] or checksum.hexdigest() != manifest["checksums"][0]:
        raise ValueError("译文编号超出计划或 input.txt 不完整，请核对 manifest.json")


def verify_alignment(row, item):
    proof = item["alignment"]
    turns = item["translation_turns"]
    if (not isinstance(proof, dict) or proof.get("version") != 2 or len(turns) != 1
            or item["recovery_turn"] != turns[0] + 1 or not proof.get("speaker")
            or proof["recovery"]["index"] != proof["history"]["index"] + 1):
        raise ValueError("新计划需要同一说话人的相邻两轮和两个完整时间戳")
    if proof.get("used_previous_lang") and proof.get("previous_lang") != item["target_lang"]:
        raise ValueError("前文语种与目标语种不一致")
    if any(e["kind"] == "switch_deferred" for e in row.get("recast", {}).get("events", [])):
        raise ValueError("检测到强制等待换人数据")
    for turn, key in ((turns[0], "history"), (turns[0]+1, "recovery")):
        ref = decode_chunk_ref(row["audios"][turn-1])
        start, end = proof[key]["speech_ms"]
        lo, hi = proof[key]["audio_ms"]
        if (not all(type(v) in (float, int) and math.isfinite(v) for v in (lo, hi, start, end))
                or [lo, hi] != [ref["start"]*1000, ref["end"]*1000]
                or not lo-1e-6 <= start < end <= hi+1e-6):
            raise ValueError(f"第 {turn} 轮真实音频区间与计划不符")
    if SPK_CHANGE in row["messages"][2 * item["recovery_turn"]]["content"]:
        raise ValueError("恢复轮发生换人")


@lru_cache(maxsize=1)
def worker_tokenizer(path):
    if not path:
        raise ValueError("Token 干预需用 --asr-tokenizer 指定训练用的本地 ASR 模型目录")
    return load_tokenizer(path)


def apply_translation(row, item, tokens, asr_tokenizer=None):
    """Return False only when a clean one-token exchange is impossible."""
    if not isinstance(row, dict) or "history_intervention" in row:
        raise ValueError("请使用未干预过的原始训练行")
    src, dst = item["source_lang"], item["target_lang"]
    languages = item.get("languages", [src])
    if (src not in LANGUAGES or dst not in LANGUAGES or not isinstance(languages, list)
            or src not in languages or set(languages).intersection({"ar", "th"})):
        raise ValueError("翻译语种不合法")
    turns, changes = item["translation_turns"], item["speaker_change_turns"]
    texts, values, recovery = item["texts"], item["translations"], item["recovery_turn"]
    v3 = item.get("version") == 3
    row["history_intervention"] = dict(source_lang=src, target_lang=dst,
                                       masked_turns=turns, recovery_turn=recovery)
    if v3:
        if changes or src == dst:
            raise ValueError("三类干预不允许换人轮或同语种翻译")
        meta = row["history_intervention"]
        meta.update(version=3, mode=item["mode"], train_line=item["train_line"],
                    timestamp_line=item["timestamp_line"], token_offset=-1, token_id=-1, original_token_id=-1)
        if item["mode"] == "token":
            if not (isinstance(texts, list) and isinstance(values, list) and len(texts) == len(values) == 1
                    and len(turns) == 1 and row["messages"][2 * turns[0]]["content"] == DIRECT + texts[0]):
                raise ValueError("Token 干预必须精确匹配原始单轮正文")
            exchange = exchange_token(worker_tokenizer(asr_tokenizer), texts[0], values[0], seed=item["train_line"])
            if exchange is None:
                del row["history_intervention"]
                return False
            replacement, fields = exchange
            values = [replacement]
            meta.update(fields)
    # 与训练模板共用轮次校验，验证原有 DIRECT、WAIT、换人标签和音频引用。
    validate_row(row, tokens, allow_header_lookup=True)
    if "alignment" in item:
        verify_alignment(row, item)
        row["history_intervention"].update(train_line=item["train_line"], timestamp_line=item["timestamp_line"])
    if decode_chunk_ref(row["audios"][0])["path"] != item.get("source_audio"):
        raise ValueError("source_audio 与音频引用不符")
    messages = row["messages"]
    if any(msg.get("loss") is False or "loss_scale" in msg for msg in messages[2::2]):
        raise ValueError("训练行已有自定义损失设置")
    if (not all(isinstance(v, list) for v in (changes, texts, values))
            or len(texts) != len(turns) or len(values) != len(turns) or any(type(t) is not int for t in changes)):
        raise ValueError("translation_turns、正文数量或 speaker_change_turns 不匹配")

    def reply(t):
        return messages[2 * t]["content"]

    if [t for t in turns if reply(t).startswith(DIRECT + SPK_CHANGE)] != changes:
        raise ValueError("speaker_change_turns 与原始换人位置不符")
    for t, text in zip(turns + [recovery], texts + [item["recovery_text"]]):
        prefix = DIRECT + SPK_CHANGE if reply(t).startswith(DIRECT + SPK_CHANGE) else DIRECT
        if (not isinstance(text, str) or not text.strip() or "<" in text or ">" in text
                or reply(t) != prefix + text):
            raise ValueError(f"第 {t} 轮原文或 recovery_text 不匹配")
    for t, value in zip(turns, values):
        if not isinstance(value, str) or not value.strip() or any(c in value for c in "<>\n\r\x00"):
            raise ValueError(f"第 {t} 轮译文为空或含有保留标记")
        messages[2 * t]["content"] = DIRECT + (SPK_CHANGE if t in changes else "") + value
    if v3:
        validate_row(row, tokens, allow_header_lookup=True)
    return True


def rewrite_batch(edits, tokens, asr_tokenizer=None):
    result = []
    for index, raw, item in edits:
        try:
            if "alignment" in item or item.get("version") == 3:
                actual = hashlib.sha256(raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n")).hexdigest()
                if actual != item["train_sha256"]:
                    raise ValueError("与抽样时的原始训练行不一致，请检查是否换了文件或轮次")
            row = json.loads(raw)
            if not apply_translation(row, item, tokens, asr_tokenizer):
                result.append((index, None, 0, None, "token"))
                continue
            updated = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            result.append((index, updated + b"\n", len(item["translation_turns"]),
                           f"{item['source_lang']}->{item['target_lang']}", item.get("mode")))
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            raise ValueError(f"训练集第 {item['train_line']} 行: {exc}") from exc
    return result


def batches(train, translations, expected_digest=None):
    # 物理行号包括空行，和 translate_pipeline.py 的分块解析一致。
    item = next(translations)
    checksum = hashlib.sha256() if expected_digest else None
    lines, edits, size = [], [], 0
    for number, raw in enumerate(train, 1):
        if checksum:
            checksum.update(raw)
        if b'"history_intervention"' in raw and "history_intervention" in json.loads(raw):
            raise ValueError(f"训练集第 {number} 行已含 history_intervention，请使用原始训练集")
        if item and item["train_line"] == number:
            edits.append((len(lines), raw, item))
            item = next(translations, None)
        lines.append(raw)
        size += len(raw)
        if size >= BATCH_BYTES:
            yield lines, edits
            lines, edits, size = [], [], 0
    if item:
        raise ValueError(f"train_line={item['train_line']} 超出训练集范围")
    if checksum and checksum.hexdigest() != expected_digest:
        raise ValueError("训练集与三类干预计划的完整文件校验不一致")
    if lines:
        yield lines, edits


def ordered_batches(source, workers, tokens, asr_tokenizer=None):
    # 只把命中的训练行发给子进程。限制预取块数，按输入顺序回收，避免整份数据常驻内存。
    executor = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
                if workers > 1 else nullcontext(None))
    with executor as pool:
        pending = deque()
        for lines, edits in source:
            if pool is None:
                yield lines, rewrite_batch(edits, tokens, asr_tokenizer)
                continue
            pending.append((lines, pool.submit(rewrite_batch, edits, tokens, asr_tokenizer) if edits else None))
            if len(pending) >= workers * 2:
                rows, task = pending.popleft()
                yield rows, task.result() if task else []
        while pending:
            rows, task = pending.popleft()
            yield rows, task.result() if task else []


def build_dataset(train_jsonl, translated_jsonl, output_jsonl, *, workers=WORKERS, tokens_file=None,
                  plan=None, legacy_plan=False, asr_tokenizer=None):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers 必须是正整数")
    train, translated, output = (Path(p).expanduser().absolute() for p in
                                 (train_jsonl, translated_jsonl, output_jsonl))
    if not legacy_plan:
        if plan is None:
            plan = next((p / "input.txt" for p in (translated.parent, translated.parent.parent)
                         if (p / "input.txt").is_file() and (p / "manifest.json").is_file()), None)
        if plan is None:
            raise ValueError("缺少新版对齐计划，请用 --plan 指定含 manifest.json 的目录下的 input.txt")
        plan = Path(plan)
        manifest = json.loads((plan.parent / "manifest.json").read_text(encoding="utf-8"))
    version = 1 if legacy_plan else manifest["inputs"]["version"]
    token_path = Path(tokens_file).expanduser() if tokens_file else Path(str(train) + ".tokens.txt")
    tokens = read_tokens(token_path)
    token_data = token_path.read_bytes()
    token_out = Path(str(output) + ".tokens.txt")
    report = output.parent / "intervention_stats.json"
    if output == report:
        raise ValueError("输出训练集与统计文件不能同名")
    for path in (output, token_out, report):
        if os.path.lexists(path):
            raise FileExistsError(f"文件已存在，请选择新输出目录: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[构建] {train}，{workers} 进程，译文 {translated}", flush=True)
    first = {"first_intervention_offset": None, "first_plain_offset": None}
    count = changed = masked = 0
    directions = Counter()
    by_mode = dict.fromkeys(V3_TURN_LIMITS, 0)
    skipped = 0
    with TemporaryDirectory(prefix=".history-", dir=output.parent) as temp:
        stage = Path(temp)
        with train.open("rb") as src, translated.open("rb") as data, (stage / output.name).open("wb") as writer:
            records = translation_rows(data, legacy=True) if legacy_plan else checked_translations(data, plan, manifest)
            source_stat = os.fstat(src.fileno())
            blocks = batches(src, records, manifest["train_sha256"] if version == 3 else None)
            for lines, updates in ordered_batches(blocks, workers, tokens, asr_tokenizer):
                indices = set()
                for index, raw, width, direction, mode in updates:
                    if raw is None:
                        skipped += 1
                        continue
                    if version == 3:
                        by_mode[mode] += 1
                    indices.add(index)
                    lines[index] = raw
                    masked += width
                    directions[direction] += 1
                changed += len(indices)
                for i, raw in enumerate(lines):
                    if not raw.isspace():
                        key = "first_intervention_offset" if i in indices else "first_plain_offset"
                        if first[key] is None:
                            first[key] = writer.tell()
                        count += 1
                        if count % 50000 == 0:
                            print(f"[进度] {count:,} 行，干预 {changed:,} 行，屏蔽 {masked:,} 轮正文", flush=True)
                    writer.write(raw)
            current_stat = train.stat()
            if not os.path.samestat(source_stat, current_stat) or (
                    source_stat.st_size, source_stat.st_mtime_ns) != (current_stat.st_size, current_stat.st_mtime_ns):
                raise ValueError("构建期间训练集发生变化，未发布结果")
            if not legacy_plan and (count != manifest["train_rows"] or
                                    current_stat.st_size != manifest["inputs"]["fingerprints"][0][2]):
                raise ValueError("训练集行数或大小与抽样时不一致，请传入原始完整训练集")
        stats = dict(output_jsonl=str(output), train_rows=count, intervention_rows=changed,
                     alignment_version=version, plan=None if legacy_plan else str(plan),
                     unchanged_rows=count - changed, masked_turns=masked, directions=dict(directions), **first)
        if version == 3:
            stats.update(by_mode=by_mode, planned_by_mode=manifest["by_mode"],
                         token_skipped_no_candidate=skipped,
                         missing_translations=manifest["selected"] - changed - skipped,
                         timestamp_rows=manifest["timestamp_rows"],
                         asr_tokenizer=str(asr_tokenizer) if asr_tokenizer else None)
            print(f"[回填] {by_mode}，缺译 {stats['missing_translations']}，无安全单 Token 可换 {skipped}", flush=True)
        (stage / report.name).write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / token_out.name).write_bytes(token_data)
        # 所有校验通过后才发布，主文件最后出现。硬链接不会替换并发任务先写出的文件。
        published = []
        try:
            for dest in (token_out, report, output):
                os.link(stage / dest.name, dest)
                published.append(dest)
        except OSError:
            for dest in published:
                if dest.samefile(stage / dest.name):
                    dest.unlink()
            raise
    print(f"[完成] {count:,} 行，干预 {changed:,} 行，屏蔽 {masked:,} 轮正文，输出 {output}", flush=True)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, nargs="?", default=TRAIN_JSONL)
    parser.add_argument("translated", type=Path, nargs="?", default=TRANSLATED_JSONL)
    parser.add_argument("output", type=Path, nargs="?", default=OUTPUT_JSONL)
    parser.add_argument("--workers", type=int, default=WORKERS, help="校验并替换历史正文的 CPU 进程数，默认 %(default)s")
    parser.add_argument("--tokens-file", type=Path, help="默认读取 TRAIN_JSONL.tokens.txt")
    parser.add_argument("--asr-tokenizer", type=Path, help="Token 干预使用的 ASR 训练模型目录，仅加载本地分词器")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", type=Path, help="新版抽样目录中的 input.txt，默认从译文上级目录查找")
    mode.add_argument("--legacy-plan", action="store_true", help="仅用于复现早期未对齐、多轮替换的旧计划")
    args = parser.parse_args(argv)
    try:
        build_dataset(args.train, args.translated, args.output, workers=args.workers, tokens_file=args.tokens_file,
                      plan=args.plan, legacy_plan=args.legacy_plan, asr_tokenizer=args.asr_tokenizer)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
