#!/usr/bin/env python3
"""单张 GPU 离线翻译 plan_history_mix.py 或 translate_pipeline.py 的 shards/part-XX/input.txt。

1. 修改 SHARDS_DIR、MODEL_PATH。先退出原 HTTP 翻译任务，保留原目录。
2. python3 translate_vllm.py --check-only   只校验分片并建立可续跑的本地任务库
3. python3 translate_vllm.py --benchmark    同一批待译短句测试 128、256、512，不提交测试译文
4. CUDA_VISIBLE_DEVICES=0 python3 translate_vllm.py   正式翻译，重跑同一命令即可续跑
使用本地 HY-MT1.5-1.8B 和 vLLM，不调用 HTTP 翻译服务。首次建库会读取 shards
父目录中的 state.sqlite3，若无则尝试 translated.jsonl。也可指定 --success-jsonl。
跨计划复用已完成的混元译文时用 --reuse-translations 旧的translated.jsonl，按语种和原文匹配。
只有 shards 也能运行。下游 build_history_intervention.py 的第二个参数请指向新生成的
vllm_translations/translated.jsonl，原 HTTP 目录的 translated.jsonl 不会被覆盖。
"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata


# --------------------------- 用户配置 ---------------------------
SHARDS_DIR = Path("/data/yb/Code/OmniCommit/Fourth/datasets/1214/aligned_history_15pct/shards")
MODEL_PATH = Path("/data/yb/models/HY-MT1.5-1.8B")  # 本地 HF 格式完整模型目录
OUTPUT_DIR = None               # 默认写到 shards 同级的 vllm_translations/，与原 HTTP 任务隔离
GPU_ID = "0"                    # 外部 CUDA_VISIBLE_DEVICES 优先，单卡运行
BATCH_SIZE = 256                # 一次最多送入多少段短句，建议实测 128/256/512
GPU_MEMORY_UTILIZATION = 0.85
MAX_MODEL_LEN = 1024            # 输入模板及输出合计上限
MAX_NEW_TOKENS = 128            # 超长输出标为失败，不把截断文本用于训练
BENCHMARK_SIZES = (128, 256, 512)
# ---------------------------------------------------------------

NAMES = {
    "zh": ("中文", "Chinese"), "en": ("英语", "English"), "ko": ("韩语", "Korean"),
    "ja": ("日语", "Japanese"), "ru": ("俄语", "Russian"), "fr": ("法语", "French"),
    "de": ("德语", "German"), "it": ("意大利语", "Italian"), "es": ("西班牙语", "Spanish"),
    "pt": ("葡萄牙语", "Portuguese"), "ar": ("阿拉伯语", "Arabic"), "th": ("泰语", "Thai"),
}
SCRIPTS = {"zh": ("CJK",), "ja": ("CJK", "HIRAGANA", "KATAKANA"), "ko": ("HANGUL",),
           "ru": ("CYRILLIC",), "th": ("THAI",), "ar": ("ARABIC",)}


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def log(msg):
    print(msg, flush=True)


def plan_files(root):
    paths = sorted((d for d in root.glob("part-*") if d.is_dir() and re.fullmatch(r"part-\d+", d.name)),
                   key=lambda d: int(d.name[5:]))
    if not paths:
        raise ValueError(f"{root} 下没有 part-XX/input.txt，请传入 shards 目录")
    digest = hashlib.sha256()
    files = []
    for i, path in enumerate(paths):
        if int(path.name[5:]) != i:
            raise ValueError("分片编号必须从 part-00 开始且连续")
        file = path / "input.txt"
        files.append(file)
        with file.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
    manifest = root.parent / "manifest.json"
    if manifest.is_file():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["checksums"][0] != digest.hexdigest() or len(info["sizes"]) != len(files):
            raise ValueError("分片与原 manifest.json 不符，请核对目录或缺失的分片")
    return files, digest.hexdigest()


def rows(files, fingerprint):
    checksum = hashlib.sha256()
    index = last = 0
    for file in files:
        with file.open("rb") as f:
            for line, raw in enumerate(f, 1):
                checksum.update(raw)
                item = json.loads(raw)
                index += 1
                train = item.get("train_line")
                src, dst = item.get("source_lang"), item.get("target_lang")
                turns, texts = item.get("translation_turns"), item.get("texts")
                changes = item.get("speaker_change_turns")
                recovery = item.get("recovery_turn")
                langs = item.get("languages")
                v3 = item.get("version") == 3
                if (type(item.get("sample_id")) is not int or item.get("sample_id") != index
                        or type(train) is not int or train <= last
                        or type(item.get("timestamp_line")) is not int or item["timestamp_line"] < 1
                        or not isinstance(langs, list) or src not in langs
                        or not isinstance(item.get("source_audio"), str) or not item["source_audio"].strip()
                        or "translations" in item or src not in NAMES or dst not in NAMES or src == dst
                        or src in ("ar", "th") or set(langs) & {"ar", "th"}
                        or not isinstance(turns, list) or not isinstance(texts, list)
                        or not 1 <= len(turns) == len(texts) <= (32 if v3 else 3)
                        or not all(type(t) is int and t > 0 for t in turns) or turns != sorted(set(turns))
                        or not isinstance(changes, list) or not all(type(t) is int for t in changes)
                        or not set(changes).issubset(turns) or changes != sorted(set(changes))
                        or type(recovery) is not int or recovery <= turns[-1]
                        or not clean(item.get("recovery_text")) or not all(clean(t) for t in texts)):
                    raise ValueError(f"{file} 第 {line} 行计划字段或顺序异常")
                if v3 and (item.get("mode") not in ("token", "sentence", "paragraph")
                           or changes or "alignment" in item
                           or item["mode"] == "token" and len(turns) != 1
                           or item["mode"] == "paragraph" and len(turns) < 2
                           or not re.fullmatch("[0-9a-f]{64}", item.get("train_sha256", ""))):
                    raise ValueError(f"{file} 第 {line} 行分组干预计划异常")
                if "alignment" in item and (not isinstance(item["alignment"], dict)
                        or item["alignment"].get("version") != 2 or len(turns) != 1
                        or recovery != turns[0]+1 or not re.fullmatch("[0-9a-f]{64}", item.get("train_sha256", ""))):
                    raise ValueError(f"{file} 第 {line} 行单轮对齐信息异常")
                last = train
                yield item
    if index == 0 or checksum.hexdigest() != fingerprint:
        raise ValueError("分片为空或运行期间发生变动，已停止")


def clean(text):
    return isinstance(text, str) and text.strip() and not any(c in text for c in "<>\x00")


def reuse(root, fingerprint, success_file):
    """只读原始任务。对已导出的成功行逐字段核对，对旧库核对合并计划的 SHA256。"""
    old_db = root.parent / "state.sqlite3"
    if not success_file and old_db.is_file():
        log(f"[复用] 只读 {old_db}，保留成功行和已完成片段，失败、超时、未处理任务重新翻译")
        with closing(sqlite3.connect(old_db.as_uri() + "?mode=ro", uri=True, timeout=2)) as old:
            old.execute("BEGIN")
            saved = old.execute("SELECT signature FROM settings WHERE id=1").fetchone()
            if not saved or json.loads(saved[0])[0] != fingerprint:
                raise ValueError("原断点库与分片不匹配，禁止跨计划复用")
            for sample, status, data in old.execute(
                    "SELECT sample,status,data FROM results WHERE status IN ('ok','partial') ORDER BY sample"):
                yield sample, status, json.loads(data)["translations"], None
        return
    path = success_file or root.parent / "translated.jsonl"
    if success_file or path.is_file():
        log(f"[复用] 只读 {path}")
        with path.open(encoding="utf-8-sig") as f:
            for raw in f:
                if raw.strip():
                    row = json.loads(raw)
                    values = row.pop("translations")
                    yield row["sample_id"], "ok", values, row
    else:
        log("[复用] 仅发现分片，按完整计划翻译。若需复用旧成功结果，可指定 --success-jsonl")


def reuse_by_text(db, path):
    """Only fill pending jobs from matching language pairs and source text, never by old IDs."""
    detector = language_detector()
    reused = 0
    with path.open(encoding="utf-8-sig") as f:
        for line, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError(f"旧译文第 {line} 行需要 JSON 对象")
            src, dst = item.get("source_lang"), item.get("target_lang")
            texts, results = item.get("texts"), item.get("translations")
            if (src not in NAMES or dst not in NAMES or src == dst
                    or not isinstance(texts, list) or not isinstance(results, list)
                    or not 1 <= len(texts) == len(results) <= (32 if item.get("version") == 3 else 3)):
                raise ValueError(f"旧译文第 {line} 行语种或正文数量异常")
            for text, result in zip(texts, results):
                if not clean(text):
                    continue
                key = src, dst, text.strip()
                job = db.execute("SELECT id FROM jobs WHERE src=? AND dst=? AND body=? AND result IS NULL",
                                 key).fetchone()
                if job:
                    checked, error = validate(result, text.strip(), dst, detector)
                    if not error:
                        db.execute("UPDATE jobs SET result=? WHERE id=?", (checked, job[0]))
                        reused += 1
            if line % 50000 == 0:
                log(f"[跨计划复用] 已扫描 {line:,} 行，匹配 {reused:,} 个独立翻译任务")
    return reused


def prepare(db, root, files, fingerprint, success_file, model, reuse_translations=None):
    # 独立 SQLite 库，按方向和去首尾空白的原文去重。旧结果保留原字符串及原行号。
    db.executescript("""
        PRAGMA locking_mode=EXCLUSIVE;
        PRAGMA synchronous=NORMAL;
        PRAGMA cache_size=-131072;
        CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS reused (sample INTEGER PRIMARY KEY, translations TEXT);
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY, src TEXT, dst TEXT, body TEXT, result TEXT, error TEXT,
            UNIQUE(src,dst,body));
    """)
    identity = [1, fingerprint, str(model), MAX_MODEL_LEN, MAX_NEW_TOKENS]
    saved = db.execute("SELECT data FROM config WHERE id=1").fetchone()
    if saved:
        info = json.loads(saved[0])
        if info["identity"][:2] != identity[:2]:
            raise ValueError("翻译分片已变，请指定不同的 --output-dir")
        if info["identity"] != identity:
            if db.execute("SELECT 1 FROM jobs WHERE result IS NOT NULL OR error IS NOT NULL LIMIT 1").fetchone():
                raise ValueError("模型路径或长度配置已变，请指定不同的 --output-dir")
            # 预检和短测都不写入模型结果，正式开跑前可调整模型目录。
            info["identity"] = identity
            with db:
                db.execute("UPDATE config SET data=? WHERE id=1", (dump(info),))
        if success_file and info["success_file"] != str(success_file):
            raise ValueError("此目录已完成旧结果导入，更换旧结果文件请指定新的 --output-dir")
        if reuse_translations and info.get("reuse_translations") != str(reuse_translations):
            raise ValueError("首次建库后不能更换跨计划译文，请指定新的 --output-dir")
        log("[续跑] 复用已建立的本地任务库，无需重新导入原断点")
        return info
    nrows = segments = reused_rows = reused_parts = 0
    with db, closing(reuse(root, fingerprint, success_file)) as prior:
        db.execute("BEGIN IMMEDIATE")
        saved = next(prior, None)
        for item in rows(files, fingerprint):
            sample = item["sample_id"]
            texts = item["texts"]
            nrows += 1
            segments += len(texts)
            prefix = []
            if saved and saved[0] == sample:
                _, status, prefix, old_item = saved
                if (old_item is not None and old_item != item or not isinstance(prefix, list)
                        or len(prefix) > len(texts) or status == "ok" and len(prefix) != len(texts)
                        or not all(clean(t) for t in prefix)):
                    raise ValueError(f"第 {sample} 条旧译文与计划不匹配")
                db.execute("INSERT INTO reused VALUES (?,?)", (sample, dump(prefix)))
                reused_rows += int(len(prefix) == len(texts))
                reused_parts += len(prefix)
                saved = next(prior, None)
            db.executemany("INSERT OR IGNORE INTO jobs(src,dst,body) VALUES (?,?,?)",
                           ((item["source_lang"], item["target_lang"], t.strip()) for t in texts[len(prefix):]))
            if nrows % 50000 == 0:
                log(f"[建库] 已扫描 {nrows:,} 行，复用 {reused_rows:,} 行")
        if saved:
            raise ValueError("旧译文编号重复、乱序或超出分片范围")
        matched = reuse_by_text(db, reuse_translations) if reuse_translations else 0
        info = dict(identity=identity, success_file=str(success_file) if success_file else None,
                    reuse_translations=str(reuse_translations) if reuse_translations else None,
                    reused_unique_jobs=matched,
                    plan_rows=nrows, segments=segments, reused_rows=reused_rows, reused_segments=reused_parts)
        db.execute("INSERT INTO config VALUES (1,?)", (dump(info),))
    return info


def prompt(src, dst, body):
    if "zh" in (src, dst):
        return f"把下文译成{NAMES[dst][0]}，只输出译文，不做解释。\n\n{body}"
    return f"Translate this text into {NAMES[dst][1]}. Return the translation only.\n\n{body}"


def validate(content, source, dst, detector):
    if not clean(content) or any(c in content.strip() for c in ("\n", "\r", chr(96) * 3)):
        return None, "empty_or_format"
    text = content.strip()
    if text.startswith(("{", "原文：", "译文：", "Translation:")):
        return None, "format"
    if text.casefold() == source.casefold():
        return None, "unchanged"
    letters = [unicodedata.name(c, "") for c in text if c.isalpha()]
    expected = SCRIPTS.get(dst, ("LATIN",))
    if not letters or sum(name.startswith(expected) for name in letters) * 2 < len(letters):
        return None, "wrong_script"
    if detector and dst not in SCRIPTS and len(letters) >= 15 and len(text.split()) >= 4:
        detected, confidence = detector.classify(text)
        if detected != dst and confidence >= 0.98:
            return None, "wrong_language"
    return text, None


def language_detector():
    try:
        from py3langid.langid import LanguageIdentifier, MODEL_FILE
    except ImportError:
        log("[语种] 使用文字系统检查，无法可靠区分英法德等拉丁语种。可选安装 py3langid")
        return None
    load = getattr(LanguageIdentifier, "from_modelpath", None) or LanguageIdentifier.from_pickled_model
    detector = load(MODEL_FILE, norm_probs=True)
    detector.set_languages([code for code in NAMES if code not in SCRIPTS])
    return detector


class Translator:
    def __init__(self, model, batch_size, benchmark):
        if not (model / "config.json").is_file():
            raise ValueError(f"请将 MODEL_PATH 或 --model 设为本地 HY-MT1.5-1.8B 目录，未找到 {model}/config.json")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", GPU_ID)
        if len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 1 or not os.environ["CUDA_VISIBLE_DEVICES"].strip():
            raise ValueError("请用 CUDA_VISIBLE_DEVICES 指定一张 GPU")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from vllm import LLM, SamplingParams
        self.detector = language_detector()
        log(f"[单卡] GPU={os.environ['CUDA_VISIBLE_DEVICES']}，模型 {model}，max_num_seqs={batch_size}")
        self.llm = LLM(model=str(model), tensor_parallel_size=1, dtype="bfloat16",
                       gpu_memory_utilization=GPU_MEMORY_UTILIZATION, max_model_len=MAX_MODEL_LEN,
                       max_num_seqs=batch_size, max_num_batched_tokens=max(8192, batch_size),
                       enable_prefix_caching=not benchmark, generation_config="vllm")
        self.tokenizer = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, n=1)

    def encode(self, items):
        # HY-MT1.5 使用专用翻译模板。直接传 token IDs，避免 vLLM 再次添加 BOS。
        prompts = [self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt(src, dst, body)}],
            tokenize=False, add_generation_prompt=False) for _, src, dst, body in items]
        ids = self.tokenizer(prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        if len(ids) != len(items):
            raise ValueError("分词结果数量异常")
        return sorted(zip(items, ids), key=lambda x: len(x[1]))

    def decode(self, encoded):
        ready, results = [], []
        for item, ids in encoded:
            if len(ids) + MAX_NEW_TOKENS > MAX_MODEL_LEN:
                results.append((None, "input_too_long", item[0]))
            else:
                ready.append((item, ids))
        if not ready:
            return results
        outputs = self.llm.generate([{"prompt_token_ids": ids} for _, ids in ready],
                                    self.params, use_tqdm=False)
        if len(outputs) != len(ready):
            raise ValueError("vLLM 返回条数与请求不一致，停止以防译文错位")
        for ((key, _, dst, body), ids), output in zip(ready, outputs):
            if list(output.prompt_token_ids) != ids:
                raise ValueError(f"任务 {key} 的输入 token 与 vLLM 回传不一致，未写入本批")
            choice, = output.outputs
            if choice.finish_reason != "stop":
                value, error = None, "truncated" if choice.finish_reason == "length" else "generation_error"
            else:
                value, error = validate(choice.text, body, dst, self.detector)
            results.append((value, error, key))
        return results


def pending(db, after, size):
    return db.execute("SELECT id,src,dst,body FROM jobs WHERE id>? AND result IS NULL AND error IS NULL "
                      "ORDER BY id LIMIT ?", (after, size)).fetchall()


def benchmark(db, model, count):
    # 一次加载，固定同一批短句和顺序。关闭前缀缓存，避免后测的档位直接复用前一档的输入。
    items = pending(db, 0, count)
    if not items:
        log("[短测] 没有待译片段")
        return
    sizes = [size for size in BENCHMARK_SIZES if size <= len(items)] or [len(items)]
    engine = Translator(model, max(sizes), True)
    encoded = engine.encode(items)
    log(f"[短测] 固定 {len(items):,} 段，仅比较生成和校验，模型加载、分词及预热不计时，不写入翻译结果")
    for size in sizes:
        engine.decode(encoded[:size])
        start = time.perf_counter()
        success = 0
        for i in range(0, len(encoded), size):
            results = engine.decode(encoded[i:i + size])
            success += sum(value is not None for value, _, _ in results)
        elapsed = max(0.001, time.perf_counter() - start)
        log(f"[短测] batch={size}，耗时 {elapsed:.2f} 秒，合格 {success:,}/{len(items):,}，"
            f"合格 {success / elapsed:.1f} 段/秒")


def translate(db, model, batch_size, remaining):
    engine = Translator(model, batch_size, False)
    start = last_log = time.perf_counter()
    done = ok = last_id = 0
    failures = Counter()
    while True:
        # 在有界范围内按输入长度排序，减少一两条长文本拖慢整个 batch 的情况。
        group = pending(db, last_id, 8 * batch_size)
        if not group:
            break
        last_id = group[-1][0]
        encoded = engine.encode(group)
        for i in range(0, len(encoded), batch_size):
            results = engine.decode(encoded[i:i + batch_size])
            bad = Counter(reason for _, reason, _ in results if reason)
            n_ok = len(results) - sum(bad.values())
            # 按长度排序后，专名、超长文本或相同短词可能集中在一批，仅对系统性生成异常暂停。
            if len(results) >= 32 and sum(bad[k] for k in (
                    "empty_or_format", "format", "truncated", "generation_error")) == len(results):
                raise ValueError(f"整批 {len(results)} 段生成异常，本批未提交。请检查模型和输出格式 {dict(bad)}")
            with db:
                db.executemany("UPDATE jobs SET result=?,error=? WHERE id=?", results)
            failures.update(bad)
            done += len(results)
            ok += n_ok
            now = time.perf_counter()
            if done == len(results) or done == remaining or now - last_log >= 10:
                elapsed = max(0.001, now - start)
                eta = (remaining - done) * elapsed / done / 60
                log(f"[翻译] 本次 {done:,}/{remaining:,} 段，合格 {ok:,}，失败 {done - ok:,}，"
                    f"合格 {ok / elapsed:.1f} 段/秒，剩余约 {eta:.1f} 分钟，失败分类 {dict(failures)}")
                last_log = now


def merge(db, files, info, out):
    log("[合并] 按原 train_line 顺序恢复，保留原始编号、换人轮次和纠错正文")
    accepted = failed = 0
    reasons = Counter()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)
        with (temp / "translated.jsonl").open("w", encoding="utf-8", newline="\n") as good, \
                (temp / "failures.jsonl").open("w", encoding="utf-8", newline="\n") as bad:
            for item in rows(files, info["identity"][1]):
                old = db.execute("SELECT translations FROM reused WHERE sample=?", (item["sample_id"],)).fetchone()
                values = json.loads(old[0]) if old else []
                errors = []
                for index in range(len(values), len(item["texts"])):
                    original = item["texts"][index]
                    result = db.execute("SELECT result,error FROM jobs WHERE src=? AND dst=? AND body=?",
                                        (item["source_lang"], item["target_lang"], original.strip())).fetchone()
                    if not result or result == (None, None):
                        raise ValueError(f"第 {item['sample_id']} 行任务未完成，未发布结果")
                    translated, reason = result
                    if reason:
                        reasons[reason] += 1
                        errors.append(dict(turn=item["translation_turns"][index], reason=reason))
                    else:
                        left = original[:len(original) - len(original.lstrip())]
                        right = original[len(original.rstrip()):]
                        values.append(left + translated + right)
                if errors:
                    failed += 1
                    bad.write(dump(dict(sample_id=item["sample_id"], train_line=item["train_line"],
                                        errors=errors)) + "\n")
                else:
                    accepted += 1
                    good.write(dump(dict(item, translations=values)) + "\n")
        if accepted + failed != info["plan_rows"]:
            raise ValueError("合并总数与计划不符")
        report = dict(info, succeeded_rows=accepted, failed_rows=failed, failed_segments_by_reason=dict(reasons))
        (temp / "translation_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        for name in ("failures.jsonl", "translation_stats.json", "translated.jsonl"):
            (temp / name).replace(out / name)
    log(f"[完成] 成功 {accepted:,} 行，剔除 {failed:,} 行，输出 {out / 'translated.jsonl'}")
    if not accepted:
        raise ValueError("没有合格译文，请检查 failures.jsonl")


def run(args):
    root = args.shards.expanduser().resolve(strict=True)
    if (root / "shards").is_dir():
        root = root / "shards"
    out = (args.output_dir or root.parent / "vllm_translations").expanduser().resolve()
    model = args.model.expanduser().resolve()
    success_file = args.success_jsonl.expanduser().resolve(strict=True) if args.success_jsonl else None
    reuse_file = args.reuse_translations.expanduser().resolve(strict=True) if args.reuse_translations else None
    if (out in (root, root.parent) or root in out.parents or
            out / "translated.jsonl" in (success_file, reuse_file)):
        raise ValueError("请为本地翻译选择独立输出目录，防止覆盖原始数据")
    if args.batch_size < 1 or (args.benchmark is not None and args.benchmark < 1):
        raise ValueError("batch 和短测片段数必须为正整数")
    files, fingerprint = plan_files(root)
    log(f"[分片] {len(files)} 份，目录 {root}")
    out.mkdir(parents=True, exist_ok=True)
    state = out / "vllm.sqlite3"
    if not state.exists() and any(out.iterdir()):
        raise ValueError(f"{out} 已包含其他文件，请指定独立输出目录")
    with closing(sqlite3.connect(state, timeout=2)) as db:
        info = prepare(db, root, files, fingerprint, success_file, model, reuse_file)
        if info.get("reuse_translations"):
            log(f"[跨计划复用] 原文和翻译方向匹配 {info['reused_unique_jobs']:,} 个独立任务")
        if args.retry_failed:
            with db:
                db.execute("UPDATE jobs SET error=NULL WHERE error IS NOT NULL")
        total, solved, errors = db.execute("SELECT COUNT(*),COUNT(result),COUNT(error) FROM jobs").fetchone()
        remaining = total - solved - errors
        log(f"[计划] {info['plan_rows']:,} 行、{info['segments']:,} 段，复用原任务 {info['reused_rows']:,} 整行，"
            f"共复用 {info['reused_segments']:,} 段")
        log(f"[本地] 去重后 {total:,} 段，已成功 {solved:,}，已失败 {errors:,}，待翻译 {remaining:,} 段")
        if args.check_only:
            return
        if args.benchmark:
            benchmark(db, model, args.benchmark)
            return
        if remaining:
            translate(db, model, args.batch_size, remaining)
        merge(db, files, info, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="?", default=SHARDS_DIR, help="包含 part-XX/input.txt 的目录")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="本地 HY-MT1.5-1.8B 模型目录")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="每批待翻译的独立片段上限")
    previous = parser.add_mutually_exclusive_group()
    previous.add_argument("--success-jsonl", type=Path, help="只用于同一计划，要求原样本编号和全部字段一致")
    previous.add_argument("--reuse-translations", type=Path, help="首次建库时按原文和翻译方向复用旧计划中的合格译文")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", nargs="?", type=int, const=2048, help="短测批大小，默认取 2048 段")
    mode.add_argument("--check-only", action="store_true", help="仅校验分片并建立断点库，无需 vLLM")
    mode.add_argument("--retry-failed", action="store_true", help="重试本地推理失败的片段，不重复推成功段")
    args = parser.parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        log("[中断] 已完成批次已保存，原命令可继续")
        return 130
    except (ValueError, KeyError, OSError, ImportError, sqlite3.Error) as exc:
        if isinstance(exc, sqlite3.OperationalError) and "locked" in str(exc).lower():
            log("[错误] 断点库被占用，请先退出原翻译任务。Ctrl+Z 仅挂起进程，请勿删除数据库。")
        else:
            log(f"[错误] {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
