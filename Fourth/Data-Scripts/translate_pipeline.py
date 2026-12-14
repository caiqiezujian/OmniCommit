#!/usr/bin/env python3
"""时间戳定额抽样 → 16 分片并发翻译 → 按原顺序合并。只需运行本脚本。

保留同目录 plan_translation.py 和 translate_history.py，前者提供对齐规则，后者提供
接口协议和校验。不会执行旧入口，不读 WAV。首次安装依赖 python3 -m pip install httpx。

运行 python3 Fourth/Data-Scripts/translate_pipeline.py。更换抽样方式后首次使用新目录。
input.txt 每行对应 sampled_train.jsonl 中一条原始训练行。只把选定的 1～3 段历史送给模型。
translated.jsonl 只包含成功行，后续按 sample_id 或 train_line 关联，不能按物理行号回填。
timeouts.jsonl 记录超时，failures.jsonl 记录其他失败。翻译期间可查看 shards/part-XX/timeouts.jsonl。
translation_stats.json 的 complete 表示全部处理完，all_succeeded 表示无跳过或失败。
保持配置和 state.sqlite3 后再次运行会跳过成功、超时和失败项。旧版本的抽样编号不复用。
"""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import closing, contextmanager, ExitStack
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import time

import plan_translation as plan
import translate_history as api


# ----------------------- 只需改这里，不用命令行参数 -----------------------
TRAIN_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/1214/train.jsonl")
TIMESTAMP_JSONL = plan.TIMESTAMP_JSONL   # 也可直接填 Path("/data/.../timestamps.jsonl")
AUDIO_ROOT = None                       # 相对音频路径的根目录，默认使用时间戳文件所在目录
OUTPUT_DIR = Path(TRAIN_JSONL).parent / "translation_15pct_16x16"  # 专用目录，不要填旧版输出目录
PERCENT = 15                            # 时间戳非空行数 × 15%，四舍五入
SEED = 20261214                         # 固定种子，原声和加噪同源时随机留一条
SHARD_COUNT = 16                        # 固定分成 16 份，不足 16 条也会生成空分片
CONCURRENCY_PER_SHARD = 16              # 每份同时最多 16 条，整个进程最多 256 个请求
TIMEOUT_SECONDS = 30                    # 单条总时限，含重试等待。超时立即跳过，永不自动重试
MAX_ATTEMPTS = 2                        # 仅非超时的临时错误重试一次
PROGRESS_EVERY = 1000
DRY_RUN = False                         # True 仅筛选和分片，改回 False 在原目录继续

# 已在 translate_history.py 中填写过的模型名、URL 和密钥可以直接复用。
# 也可把等号右侧改成字符串。不要提交真实密钥，支持环境变量 TRANSLATION_API_KEY。
MODEL_NAME = api.MODEL_NAME
API_URL = api.API_URL
API_KEY = api.API_KEY
EXTRA_PARAMS = api.EXTRA_PARAMS
# ----------------------------------------------------------------------


@contextmanager
def settings():
    if any(type(n) is not int or n < 1 for n in
           (CONCURRENCY_PER_SHARD, PERCENT, PROGRESS_EVERY, MAX_ATTEMPTS)) or PERCENT > 100:
        raise api.Problem("请检查百分比、并发、进度及重试配置")
    if not math.isfinite(TIMEOUT_SECONDS) or TIMEOUT_SECONDS <= 0:
        raise api.Problem("TIMEOUT_SECONDS 需要大于零")
    config = dict(MODEL_NAME=MODEL_NAME, API_URL=API_URL, API_KEY=API_KEY, EXTRA_PARAMS=EXTRA_PARAMS,
                  DRY_RUN=DRY_RUN, TIMEOUT_SECONDS=TIMEOUT_SECONDS)
    original = {k: getattr(api, k) for k in config}
    try:
        for k, v in config.items():
            setattr(api, k, v)
        api.check_config()
        yield
    finally:
        for k, v in original.items():
            setattr(api, k, v)


def part(out, index):
    return out / "shards" / f"part-{index:02d}"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def sample_offsets(candidates, quota, counts):
    """对唯一时间戳做等概率蓄水池抽样。入池后，同源的多个合格训练行再做一次 1 选 N。

    离池的时间戳不再入池。全量只保留每条时间戳一个标记，入选项只保留候选文件偏移。
    """
    draw = random.Random(SEED)
    variant = random.Random(f"variant:{SEED}")
    seen = bytearray(counts["timestamp_rows"] + 1)
    slots, selected = [], {}
    unique = unsupported = 0
    for i, offset, raw in plan.records(candidates):
        if i % 100000 == 0:
            api.log(f"[去重抽样] 已检查 {i:,} 行，合格时间戳 {unique:,} 条")
        _, item = json.loads(raw)
        try:
            api.validate({"sample_id": i, **item})
        except api.Problem:
            unsupported += 1
            continue
        stamp = item["timestamp_line"]
        if stamp >= len(seen):  # 空白行不计入总数，但物理行号仍须保留。
            seen.extend(bytes(stamp + 1 - len(seen)))
        if seen[stamp]:
            if stamp in selected:
                n, previous = selected[stamp]
                selected[stamp] = n + 1, offset if variant.randrange(n + 1) == 0 else previous
            continue
        seen[stamp] = 1
        unique += 1
        if len(slots) < quota:
            slots.append(stamp)
        else:
            position = draw.randrange(unique)
            if position >= quota:
                continue
            del selected[slots[position]]
            slots[position] = stamp
        selected[stamp] = (1, offset)

    counts.update(eligible_timestamps=unique, excluded_by_translation_check=unsupported,
                  selected=len(selected), shortfall=quota - len(selected))
    return sorted(offset for _, offset in selected.values())


def prepare_inputs(train_path, stamp_path, root, stage, work):
    counts = Counter()
    candidates = work / "candidates.jsonl"
    with train_path.open("rb") as train, stamp_path.open("rb") as stamps, \
            closing(sqlite3.connect(str(work / "index.db"))) as db, \
            candidates.open("w", encoding="utf-8", newline="\n") as candidate_file, \
            (stage / "skipped.jsonl").open("w", encoding="utf-8", newline="\n") as skips:
        api.log(f"[时间戳] {stamp_path}")
        plan.index_timestamps(db, stamps, root, True, counts)
        total = counts["timestamp_rows"]
        if not total:
            raise api.Problem("时间戳文件没有数据")
        quota = (total * PERCENT + 50) // 100
        api.log(f"[抽样] 时间戳 {total:,} 条，目标 {quota:,} 条。正在筛选 {train_path}")
        scan = plan.scan(train, stamps, db, train_path.parent, candidate_file, skips,
                         random.Random(f"plan:{SEED}"))
    report = dict(counts, **scan, requested=quota, percent=PERCENT, seed=SEED)
    with candidates.open("rb") as source, train_path.open("rb") as train, \
            (stage / "input.txt").open("wb") as complete, (stage / "sampled_train.jsonl").open("wb") as raw:
        offsets = sample_offsets(source, quota, report)
        n, extra = divmod(len(offsets), SHARD_COUNT)
        sizes = [n + (i < extra) for i in range(SHARD_COUNT)]
        idx = segments = 0
        directions = Counter()
        for i, size in enumerate(sizes):
            folder = part(stage, i)
            folder.mkdir(parents=True)
            with (folder / "input.txt").open("wb") as shard:
                for _ in range(size):
                    source.seek(offsets[idx])
                    train_offset, item = json.loads(source.readline())
                    idx += 1
                    line = (api.dumps({"sample_id": idx, **item}) + "\n").encode()
                    complete.write(line)
                    shard.write(line)
                    train.seek(train_offset)
                    plan.raw_line(raw, train.readline())
                    segments += len(item["texts"])
                    directions[f"{item['source_lang']}->{item['target_lang']}"] += 1
                    if idx % 50000 == 0:
                        api.log(f"[写入] {idx:,}/{len(offsets):,} 条")
    report.update(translation_texts=segments, directions=dict(directions), shard_sizes=sizes)
    api.write_json(stage / "stats.json", report)
    return report


def prepare(out):
    train = Path(TRAIN_JSONL).expanduser().resolve(strict=True)
    stamps = Path(TIMESTAMP_JSONL).expanduser().resolve(strict=True)
    root = Path(AUDIO_ROOT).expanduser().resolve() if AUDIO_ROOT else stamps.parent

    def identity():
        return dict(version=1, train=str(train), timestamps=str(stamps), root=str(root), percent=PERCENT,
                    seed=SEED, shards=SHARD_COUNT, fingerprints=[list(plan.fingerprint(f)) for f in (train, stamps)])

    def checksums(path):
        return [digest(path / "input.txt")] + [digest(part(path, i) / "input.txt") for i in range(SHARD_COUNT)]

    inputs = identity()
    if (out / "manifest.json").is_file():
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if inputs != manifest["inputs"] or manifest["checksums"] != checksums(out):
            raise api.Problem("输入、抽样配置或分片已变化，原结果已保留，请更换 OUTPUT_DIR")
        return manifest
    if out.exists() and any(out.iterdir()):
        raise api.Problem("请使用新的 OUTPUT_DIR，不能覆盖其他任务的文件")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        stage = work / "result"
        stage.mkdir()
        stats = prepare_inputs(train, stamps, root, stage, work)
        if inputs != identity():
            raise api.Problem("筛选期间源文件发生变化，请重新运行")
        manifest = dict(inputs=inputs, checksums=checksums(stage), sizes=stats["shard_sizes"],
                        selected=stats["selected"], requested=stats["requested"])
        api.write_json(stage / "manifest.json", manifest)
        if out.exists():
            out.rmdir()  # 仅能移除此前确认的空目录
        stage.rename(out)
    return manifest


def detector():
    """可选的本地拉丁语种复核，不请求第二个模型服务。"""
    try:
        from py3langid.langid import LanguageIdentifier, MODEL_FILE
    except ImportError:
        api.log("[语种] 基础文字检查。可选安装 py3langid 加强英法德等语种的检查")
        return None
    model = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
    model.set_languages(["en", "fr", "de", "es", "pt", "it"])
    return model


def check_target(translations, dst, language_model):
    for text in translations:
        letters = Counter(api.alphabet(c) for c in text if c.isalpha())
        total = sum(letters.values())
        scripts = api.SCRIPT.get(dst, {"Latin"})
        if total >= 2 and not any(letters[s] for s in scripts):
            if letters["Latin"] != total or len(text.split()) >= 3:
                raise api.Rejected("wrong_language")
        if language_model and scripts == {"Latin"} and letters["Latin"] >= 15 and len(text.split()) >= 4:
            detected, confidence = language_model.classify(text)
            if detected != dst and confidence >= 0.98:
                raise api.Rejected("wrong_language")


def setup_state(db, manifest):
    db.executescript("""
        PRAGMA locking_mode=EXCLUSIVE;
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, signature TEXT);
        CREATE TABLE IF NOT EXISTS results (sample INTEGER PRIMARY KEY, status TEXT, data TEXT);
    """)
    signature = api.dumps([manifest["checksums"][0], api.signature()])
    saved = db.execute("SELECT signature FROM settings WHERE id=1").fetchone()
    if saved and saved[0] != signature:
        raise api.Problem("模型、接口、提示词或任务发生变化，请使用新的 OUTPUT_DIR")
    with db:
        db.execute("INSERT OR IGNORE INTO settings VALUES (1,?)", (signature,))


class Pipeline:
    def __init__(self, db, out, manifest):
        self.db, self.out = db, out
        self.sizes = manifest["sizes"]
        self.total = manifest["selected"]
        self.counts = Counter(dict(db.execute("SELECT status,COUNT(*) FROM results GROUP BY status")))
        self.resumed = self.done = sum(self.counts.values())
        self.sent = self.active = self.peak = 0
        self.started = self.last_log = time.monotonic()
        self.last_done = self.done
        self.language_model = None

    def progress(self, force=False):
        now = time.monotonic()
        if not force and self.done - self.last_done < PROGRESS_EVERY and now - self.last_log < 30:
            return
        speed = (self.done - self.resumed) / max(now - self.started, .001)
        eta = f"{(self.total - self.done) / speed / 60:.1f} 分钟" if speed else "待估算"
        api.log(f"[翻译] {self.done:,}/{self.total:,} 行，成功 {self.counts['ok']:,}，"
                f"超时 {self.counts['timeout']:,}，失败 {self.counts['failed']:,}，"
                f"在途 {self.active}，本次请求 {self.sent:,}，{speed:.1f} 行/秒，剩余 {eta}")
        self.last_done, self.last_log = self.done, now

    async def translate(self, client, item, shard):
        started = time.monotonic()
        attempts = 0

        async def request():
            nonlocal attempts
            for attempt in range(1, MAX_ATTEMPTS + 1):
                attempts = attempt
                self.sent += 1
                self.active += 1
                self.peak = max(self.active, self.peak)
                try:
                    values, issues = await api.translate_batch(
                        client, item["source_lang"], item["target_lang"], item["texts"])
                    check_target(values, item["target_lang"], self.language_model)
                    return "ok", {"translations": values, "issues": issues}
                except api.Rejected as exc:
                    if exc.reason in ("timeout", "http_408", "http_504"):
                        return "timeout", {"reason": "timeout", "detail": exc.reason}
                    delay = max(exc.delay, random.uniform(.5, 1.0) * 2 ** min(5, attempt - 1))
                    if (exc.permanent or attempt == MAX_ATTEMPTS
                            or time.monotonic() + delay >= started + TIMEOUT_SECONDS):
                        return "failed", {"reason": exc.reason}
                finally:
                    self.active -= 1
                await asyncio.sleep(delay)

        try:
            status, data = await asyncio.wait_for(request(), timeout=TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            status, data = "timeout", {"reason": "timeout", "detail": "deadline"}
        data["attempts"] = attempts
        if status != "ok":
            data.update({k: item[k] for k in ("sample_id", "train_line", "timestamp_line",
                                              "translation_turns", "source_lang", "target_lang")})
            data.update(shard=shard, duration_ms=round((time.monotonic() - started) * 1000, 1))
            if status == "timeout":
                data["timeout_seconds"] = TIMEOUT_SECONDS
        return status, data

    async def worker(self, client, shard, stream, log):
        # 同一分片的协程共享顺序迭代器。取行和查断点不含 await，不会重复领取。
        for raw in stream:
            item = json.loads(raw)
            idx = item["sample_id"]
            if self.db.execute("SELECT 1 FROM results WHERE sample=?", (idx,)).fetchone():
                continue
            status, data = await self.translate(client, item, shard)
            with self.db:
                self.db.execute("INSERT INTO results VALUES (?,?,?)", (idx, status, api.dumps(data)))
            if status == "timeout":
                plan.dump_line(log, data)
            self.done += 1
            self.counts[status] += 1
            self.progress()

    async def run(self):
        try:
            import httpx
        except ImportError:
            raise api.Problem("请先运行 python3 -m pip install httpx") from None
        self.language_model = detector()
        capacity = SHARD_COUNT * CONCURRENCY_PER_SHARD
        limits = httpx.Limits(max_connections=capacity, max_keepalive_connections=capacity)
        async with httpx.AsyncClient(limits=limits, timeout=TIMEOUT_SECONDS) as client:
            # 每个分片独立领取，某个请求慢不会阻塞同一分片的其他请求。
            with ExitStack() as stack:
                workers = []
                try:
                    for shard, size in enumerate(self.sizes):
                        folder = part(self.out, shard)
                        stream = stack.enter_context((folder / "input.txt").open("rb"))
                        log = stack.enter_context((folder / "timeouts.jsonl").open(
                            "a", encoding="utf-8", newline="\n", buffering=1))
                        for _ in range(min(CONCURRENCY_PER_SHARD, size)):
                            workers.append(asyncio.create_task(self.worker(client, shard, stream, log)))
                    await asyncio.gather(*workers)
                finally:
                    for task in workers:
                        task.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)
        self.progress(force=True)

    def merge(self, manifest):
        """分片连续且等长或相差一行。按分片号、原始 sample_id 读取，跳过失败但绝不重编号。"""
        api.log("[合并] 正在按原顺序校验并汇总全部分片")
        files = ("translated.jsonl", "timeouts.jsonl", "failures.jsonl", "review.jsonl")
        total = reviewed = attempts = 0
        per_shard, reasons = [], Counter()
        checksum = hashlib.sha256()
        with tempfile.TemporaryDirectory(dir=self.out) as tmp:
            stage = Path(tmp)
            with ExitStack() as stack:
                good, timed, bad, review = (stack.enter_context(
                    (stage / name).open("w", encoding="utf-8", newline="\n")) for name in files)
                for shard, size in enumerate(self.sizes):
                    folder = part(self.out, shard)
                    counts = Counter()
                    with (folder / "input.txt").open("rb") as stream, \
                            (folder / "translated.jsonl.tmp").open("w", encoding="utf-8", newline="\n") as piece:
                        for raw in stream:
                            checksum.update(raw)
                            total += 1
                            item = json.loads(raw)
                            row = self.db.execute("SELECT status,data FROM results WHERE sample=?", (total,)).fetchone()
                            if item["sample_id"] != total or not row:
                                raise api.Problem(f"第 {total} 条任务缺失或编号异常，未发布结果")
                            status, data = row[0], json.loads(row[1])
                            counts[status] += 1
                            attempts += data["attempts"]
                            if status != "ok":
                                reasons[data["reason"]] += 1
                                plan.dump_line(timed if status == "timeout" else bad, data)
                                continue
                            if len(data["translations"]) != len(item["texts"]):
                                raise api.Problem(f"第 {total} 条译文数量不一致")
                            line = api.dumps(dict(item, translations=data["translations"])) + "\n"
                            good.write(line)
                            piece.write(line)
                            if data["issues"]:
                                reviewed += 1
                                for issue in data["issues"]:
                                    issue["turn"] = item["translation_turns"][issue["item_id"]]
                                plan.dump_line(review, dict(sample_id=total, train_line=item["train_line"],
                                                            issues=data["issues"]))
                    if sum(counts.values()) != size:
                        raise api.Problem(f"分片 {shard} 行数异常")
                    (folder / "translated.jsonl.tmp").replace(folder / "translated.jsonl")
                    per_shard.append(dict(shard=shard, rows=size, **counts))
            if (total != self.total or self.done != total or checksum.hexdigest() != manifest["checksums"][0]
                    or digest(self.out / "input.txt") != manifest["checksums"][0]):
                raise api.Problem("总输入或分片在运行期间发生了变化，未发布结果")
            for name in files:
                (stage / name).replace(self.out / name)
        report = dict(complete=True, all_succeeded=self.counts["ok"] == total, plan_rows=total,
                      succeeded_rows=self.counts["ok"], timeout_rows=self.counts["timeout"],
                      failed_rows=self.counts["failed"], pending_rows=0, review_rows=reviewed,
                      reasons=dict(reasons), shards=per_shard, api_attempts=self.sent,
                      cumulative_attempts=attempts, resume_skipped_rows=self.resumed, peak_requests=self.peak,
                      concurrency_per_shard=CONCURRENCY_PER_SHARD, timeout_seconds=TIMEOUT_SECONDS,
                      elapsed_seconds=round(time.monotonic() - self.started, 2))
        api.write_json(self.out / "translation_stats.json", report)
        api.log(f"[完成] 成功 {self.counts['ok']:,}，超时跳过 {self.counts['timeout']:,}，"
                f"其他失败 {self.counts['failed']:,}。结果 {self.out / 'translated.jsonl'}")


def execute():
    out = Path(OUTPUT_DIR).expanduser().resolve()
    with settings():
        manifest = prepare(out)
        api.log(f"[分片] 目标 {manifest['requested']:,} 行，实际 {manifest['selected']:,} 行，"
                f"{SHARD_COUNT} 份 × {CONCURRENCY_PER_SHARD} 并发，单条限时 {TIMEOUT_SECONDS} 秒")
        if DRY_RUN:
            api.log(f"[仅筛选] {out / 'input.txt'}，未请求模型")
            return 0
        if not manifest["selected"]:
            api.log(f"[提示] 没有入选的训练行，请检查 {out / 'stats.json'} 和 skipped.jsonl")
        with closing(sqlite3.connect(str(out / "state.sqlite3"), timeout=1)) as db:
            setup_state(db, manifest)
            runner = Pipeline(db, out, manifest)
            api.log(f"[断点] 已处理 {runner.resumed:,} 行（含已跳过项）")
            if runner.done < runner.total:
                asyncio.run(runner.run())
            runner.merge(manifest)
    return 0


def main():
    try:
        return execute()
    except KeyboardInterrupt:
        api.log("[中断] 已落盘的任务下次自动跳过，保持原配置重新运行即可")
        return 130
    except (api.Problem, OSError, sqlite3.Error, ValueError) as exc:
        api.log(f"[错误] {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
