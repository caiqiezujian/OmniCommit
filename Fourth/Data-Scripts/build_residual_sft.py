#!/usr/bin/env python3
"""从 1 秒 SFT 中按语种抽样，整条去人声，用全 WAIT 样本替换原训练行。

在 Fourth 目录运行 python3 -u Data-Scripts/build_residual_sft.py
依赖 numpy、scipy、soundfile、onnxruntime 和本仓库的 fourth_asr。
不调用 ASR，不依赖 weak_speech.py 或 batch_residual.py，不改原始 WAV 和训练集。
"""
from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
import errno
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import wave

# ===== 服务器配置。只需修改这里，直接运行脚本即可。=====
TRAIN_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/sft90_gspo10_1128/recast/train.1000ms.jsonl")
OUTPUT_ROOT = TRAIN_JSONL.parent.parent / "residual_20000"
MODEL = Path(__file__).resolve().with_name("gtcrn_simple.onnx")
DOWNLOAD_IF_MISSING = True        # 仅下载下面固定版本的模型，不发送任何训练数据
SAMPLE_COUNT = 20_000             # 录音条数，不是 1 秒块数
WORKERS = 32                      # 每个 CPU 进程只创建一个推理会话
SEED = 20261218
WARMUP_SECONDS = 2.0              # 正序预热，预热段不写入 WAV
REVIEW_RATIO = 0.4                # 残差/原声的 RMS 比值，仅标记，仍按要求监督 WAIT
# ===========================================================

if __name__ in ("__main__", "__mp_main__"):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, SPK_CHANGE, get_protocol
from fourth_asr.recast import build_sft_row
from fourth_asr.sft_checks import read_tokens, validate_row

RATE, FFT, HOP = 16000, 512, 256
WINDOW = np.sqrt(np.hanning(FFT + 1)[:-1])
PROTOCOL = get_protocol("speaker")
REV = "502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73"
MODEL_URL = f"https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/{REV}/stream/onnx_models/gtcrn_simple.onnx"
SHA256 = "b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87"
SESSION = None


def json_line(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def row_hash(raw):
    return hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest()


def weights(model):
    if model.is_file():
        data = model.read_bytes()
    elif DOWNLOAD_IF_MISSING:
        print(f"[模型] 本地缺少 {model}，下载 GTCRN 固定版本", flush=True)
        try:
            with urlopen(MODEL_URL, timeout=45) as response:
                data = response.read(1_200_000)
        except OSError as exc:
            raise ValueError(f"下载失败，请手动放置 {model}，来源 {MODEL_URL}，{exc}") from exc
    else:
        raise ValueError(f"请将 {MODEL_URL} 保存到 {model}")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"GTCRN 权重校验失败，请核对 {model}，来源 {MODEL_URL}")
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        with model.open("xb") as out:
            out.write(data)
    return data


def init_worker(data):
    import onnxruntime as ort
    global SESSION
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    SESSION = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])


def read_audio(path, end, open_end):
    """按训练引用读取真实采样，不能把尾块的补零或未监督的尾段带入残差。"""
    with sf.SoundFile(str(path)) as audio:
        rate = audio.samplerate
        frames = round(end * rate)
        if not 0 < frames <= len(audio) or (not open_end and frames != len(audio)):
            raise ValueError("训练引用和原音频时长不一致")
        pcm = audio.read(frames, dtype="float32", always_2d=True)
    if len(pcm) != frames or not np.isfinite(pcm).all():
        raise ValueError("源音频截断或包含无效数值")
    x = pcm.mean(axis=1, dtype=np.float32)
    if rate != RATE:
        from scipy.signal import resample_poly
        divisor = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // divisor, rate // divisor).astype(np.float32)
    return x


def estimate_voice(x, session):
    # 每条录音重置状态。整段只跑一条序列，绝不在每秒边界重置。
    state = {v.name: np.zeros(v.shape, np.float32) for v in session.get_inputs() if v.name != "mix"}
    padded = np.pad(x, (HOP, HOP + (-len(x)) % HOP), mode="reflect" if len(x) > 1 else "edge")
    output = np.zeros_like(padded)
    for start in range(0, len(padded) - FFT + 1, HOP):
        span = slice(start, start + FFT)
        spec = np.fft.rfft(padded[span] * WINDOW)
        mix = np.stack((spec.real, spec.imag), axis=-1).astype(np.float32)[None, :, None, :]
        enh, conv, tra, inter = session.run(
            ["enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"], {"mix": mix, **state})
        state = dict(conv_cache=conv, tra_cache=tra, inter_cache=inter)
        y = enh[0, :, 0, :]
        output[span] += np.fft.irfft(y[:, 0] + 1j * y[:, 1], n=FFT) * WINDOW
    return output[HOP:HOP + len(x)]


def residual(x, session, warmup_seconds):
    # 先让模型听一遍开头，再从头处理。只保留正式部分，不能把预热音频写入训练。
    n = min(len(x), round(warmup_seconds * RATE))
    voice = estimate_voice(np.concatenate((x[:n], x)) if n else x, session)[n:]
    res = x - voice
    if len(res) != len(x) or not np.isfinite(res).all():
        raise ValueError("残差长度或数值异常")
    return res


def rms_ratio(res, original):
    ref = np.linalg.norm(original.astype(np.float64))
    return float(np.linalg.norm(res.astype(np.float64)) / ref) if ref else None


def process_one(job):
    path, end, open_end, dst, warmup = job
    x = read_audio(path, end, open_end)
    res = residual(x, SESSION, warmup)
    peak = float(np.max(np.abs(res)))
    gain = min(1.0, (32767 / 32768) / peak) if peak else 1.0
    samples = np.rint(res * (32768 * gain)).clip(-32768, 32767).astype("<i2")
    with wave.open(str(dst), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes(samples.tobytes())
    head = 2 * RATE
    return dict(frames=len(x), seconds=len(x) / RATE, gain=gain, residual_rms_ratio=rms_ratio(res, x),
                first_2s_rms_ratio=rms_ratio(res[:head], x[:head]))


# 正常读取同目录 turns.jsonl。只有训练 JSONL 时按文字系统尽可能覆盖，不把拉丁文字都当成英语。
SCRIPTS = {"hangul": r"[가-힣]", "kana": r"[ぁ-ヿ]", "han": r"[一-鿿]", "latin": r"[A-Za-z]",
           "cyrillic": r"[Ѐ-ӿ]", "arabic": r"[\u0600-\u06ff]", "thai": r"[\u0e00-\u0e7f]",
           "devanagari": r"[\u0900-\u097f]"}
ALIASES = {"cmn": "zh", "zho": "zh", "eng": "en", "kor": "ko", "jpn": "ja", "tha": "th",
           "arb": "ar", "ara": "ar", "rus": "ru", "deu": "de", "fra": "fr", "ita": "it",
           "spa": "es", "por": "pt"}


def language_groups(tags):
    if not isinstance(tags, list) or not all(isinstance(s, str) for s in tags):
        raise ValueError("turns.jsonl 的 languages 必须是语种列表")
    codes = {s.strip().lower().replace("_", "-").split("-")[0] for s in tags if s and s.strip()}
    return sorted({ALIASES.get(code, code) for code in codes}) or ["unknown"]


def fallback_groups(row):
    if row.get("recast", {}).get("chunk_ms") != 1000 or "history_intervention" in row:
        return []
    text = "".join(m["content"][len(DIRECT):] for m in row["messages"][2::2]
                   if m["content"].startswith(DIRECT)).replace(SPK_CHANGE, "")
    if not text.strip():
        return []
    return ["script:" + name for name, pattern in SCRIPTS.items() if re.search(pattern, text)] or ["unknown"]


def records(train, turns):
    with train.open("rb") as data, (turns.open("rb") if turns else nullcontext()) as index:
        for line, raw in enumerate(data, 1):
            meta = index.readline() if index else None
            if not raw.strip() or (index and not meta):
                raise ValueError(f"训练集第 {line} 行为空或缺少对应的 turns.jsonl 记录")
            yield line, raw, meta
        if index and index.readline():
            raise ValueError("turns.jsonl 比训练集多行")


def index_training(train, turns):
    # 只保存偏移和行号，不把整份 SFT 读进内存。多语种录音在总池里只占一行。
    groups = defaultdict(lambda: array("I"))
    eligible = array("I")
    offsets = array("Q", [0])
    digest = hashlib.sha256()
    offset = 0
    for line, raw, meta in records(train, turns):
        offsets.append(offset)
        offset += len(raw)
        digest.update(raw)
        try:
            if meta:
                digest.update(meta)
                info = json.loads(meta)
                if info["train_sha256"] != row_hash(raw):
                    raise ValueError("turns.jsonl 与训练行不匹配，请使用同一次重铸的文件")
                tags = language_groups(info["languages"])
            else:
                tags = fallback_groups(json.loads(raw))
            if tags:
                eligible.append(line)
                for tag in tags:
                    groups[tag].append(line)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"训练集第 {line} 行: {exc}") from exc
        if line % 100000 == 0:
            print(f"[索引] {line:,} 行", flush=True)
    print(f"[索引] {len(offsets)-1:,} 行，分组 {dict(sorted((k,len(v)) for k,v in groups.items()))}", flush=True)
    return groups, eligible, offsets, digest.digest()


def balanced_lines(groups, eligible, seed):
    """每个语种先抽一条，再从所有剩余行等概率无放回抽样，避免小语种整桶改为 WAIT。"""
    rng = random.Random(seed)
    used = set()
    for tag in sorted(groups, key=lambda t: (len(groups[t]), t)):
        bucket = groups[tag]
        start = rng.randrange(len(bucket))
        for i in range(len(bucket)):
            line = bucket[(start + i) % len(bucket)]
            if line not in used:
                used.add(line)
                yield line, tag
                break
    groups.clear()
    while eligible:
        i = rng.randrange(len(eligible))
        line = eligible[i]
        eligible[i] = eligible[-1]
        eligible.pop()
        if line not in used:
            yield line, "random"


def source_info(row):
    if "history_intervention" in row or row.get("recast", {}).get("chunk_ms") != 1000:
        raise ValueError("跳过非原始 1 秒重铸行")
    if DIRECT not in validate_row(row, PROTOCOL.tokens):
        raise ValueError("跳过已有的全 WAIT 行")
    last = decode_chunk_ref(row["audios"][-1])
    if len(row["audios"]) != math.ceil(last["end"]):
        raise ValueError("跳过已合并的音频轮")
    opened = any(item["kind"] == "annotation_end" for item in row["recast"]["events"])
    return Path(last["path"]), last["end"], opened


def generate_audio(train, groups, eligible, offsets, audio_dir, data, count, workers, seed, warmup, errors):
    choices = balanced_lines(groups, eligible, seed)
    results, pending = {}, {}
    failures = 0
    exhausted = False

    def failed(line, error):
        nonlocal failures
        failures += 1
        errors.write(json_line(dict(train_line=line, error=str(error))))
        if failures <= 5 or failures % 1000 == 0:
            print(f"[跳过] 训练行 {line}，{error}", file=sys.stderr, flush=True)

    # spawn 避免把主进程中几百万行的索引和打开的文件复制给音频处理进程。
    with train.open("rb") as src, ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"),
            initializer=init_worker, initargs=(data,)) as pool:
        while len(results) < count:
            while not exhausted and len(pending) < min(2 * workers, count - len(results)):
                try:
                    line, tag = next(choices)
                except StopIteration:
                    exhausted = True
                    break
                src.seek(offsets[line])
                try:
                    path, end, opened = source_info(json.loads(src.readline()))
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    failed(line, exc)
                    continue
                name = f"row-{line:09d}_residual.wav"
                job = (path, end, opened, audio_dir / name, warmup)
                pending[pool.submit(process_one, job)] = (line, tag, path, name)
            if not pending:
                break
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                line, tag, path, name = pending.pop(future)
                try:
                    quality = future.result()
                except (BrokenProcessPool, ImportError, MemoryError):
                    raise
                except Exception as exc:
                    # ONNX Runtime 的部分单文件推理异常直接继承 Exception。
                    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EROFS, errno.EDQUOT):
                        raise
                    (audio_dir / name).unlink(missing_ok=True)
                    failed(line, exc)
                    continue
                review = any(v is None or v > REVIEW_RATIO for v in
                             (quality["residual_rms_ratio"], quality["first_2s_rms_ratio"]))
                results[line] = dict(train_line=line, source=str(path), file=name, group=tag,
                                     needs_review=review, **quality)
                if len(results) % 100 == 0 or len(results) == count:
                    print(f"[去人声] 已完成 {len(results):,}/{count:,}，跳过 {failures:,}", flush=True)
    if not results:
        raise ValueError("没有成功生成的残差，未发布新训练集")
    return results, failures


def replace_recording(raw, path, info):
    old = json.loads(raw)
    if old["recast"]["source_audio"] != info["source"]:
        raise ValueError("训练集源路径发生变化")
    new = build_sft_row([], path, info["frames"], RATE, 1000, "normalized",
                        protocol=PROTOCOL, silence_only=True)
    new["messages"][0] = old["messages"][0]
    if len(new["audios"]) != len(old["audios"]):
        raise ValueError(f"训练行 {info['train_line']} 处理前后音频轮数不一致")
    validate_row(new, PROTOCOL.tokens)
    return json_line(new), len(new["audios"])


def publish_train(train, turns, expected, stage, root, replacements):
    out = stage / "train"
    out.mkdir()
    target = out / "train.1000ms.jsonl"
    counts = Counter()
    verify = hashlib.sha256()
    written = 0
    with target.open("xb") as dst, (out / "turns.jsonl").open("xb") if turns else nullcontext() as index, \
            (stage / "manifest.jsonl").open("xb") as manifest:
        for line, raw, meta in records(train, turns):
            verify.update(raw)
            if meta:
                verify.update(meta)
            if line in replacements:
                info = replacements[line]
                wav = root / "audio" / info["file"]
                if not meta:
                    info["source_languages"] = fallback_groups(json.loads(raw))
                raw, n = replace_recording(raw, wav, info)
                if meta:
                    entry = json.loads(meta)
                    info["source_languages"] = language_groups(entry["languages"])
                    entry.update(turn_languages=[None] * n, train_sha256=row_hash(raw))
                    meta = json_line(entry)
                counts.update(info["source_languages"])
                manifest.write(json_line(dict(info, residual_audio=str(wav), audio_waits=n)))
                written += 1
            dst.write(raw)
            if index:
                index.write(meta)
            if line % 100000 == 0:
                print(f"[写入] {line:,} 行，已替换 {written:,} 条", flush=True)
    if verify.digest() != expected or written != len(replacements):
        raise ValueError("处理期间输入内容变化或替换数量不符，未发布新训练集")
    for token_path in (out / "token.txt", Path(str(target) + ".tokens.txt")):
        token_path.write_bytes(("\n".join(PROTOCOL.tokens) + "\n").encode())
    return dict(sorted(counts.items()))


def build(train, root, model, *, count=SAMPLE_COUNT, workers=WORKERS, seed=SEED, warmup=WARMUP_SECONDS):
    train, root = train.resolve(strict=True), root.resolve()
    if root.exists():
        raise FileExistsError(f"目标目录已经存在，避免覆盖，请更换 OUTPUT_ROOT: {root}")
    if count <= 0 or workers <= 0 or not 0 <= warmup <= 10:
        raise ValueError("抽样条数和进程数必须为正，预热秒数应在 0 至 10 之间")
    turns = train.with_name("turns.jsonl")
    if not turns.is_file():
        print("[提示] 未找到 turns.jsonl，按正文的文字系统抽样，无法区分所有同文字语种。", flush=True)
        turns = None
    for tokens in (Path(str(train) + ".tokens.txt"), train.with_name("token.txt")):
        if tokens.is_file() and read_tokens(tokens) != set(PROTOCOL.tokens):
            raise ValueError(f"输入 token 清单与 speaker 协议不一致: {tokens}")
    # 开始扫描大文件之前验证模型、CPU 推理和重采样依赖。
    import scipy.signal
    data = weights(model)
    init_worker(data)
    residual(np.zeros(FFT, dtype=np.float32), SESSION, 0)
    print(f"[开始] {train}，目标 {count:,} 条，{workers} 进程，开头预热 {warmup:g} 秒", flush=True)
    groups, eligible, offsets, digest = index_training(train, turns)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".residual-", dir=root.parent) as tmp:
        stage = Path(tmp) / "result"
        audio = stage / "audio"
        audio.mkdir(parents=True)
        with (stage / "failed.jsonl").open("xb") as failed:
            results, failures = generate_audio(train, groups, eligible, offsets, audio, data, count,
                                               min(count, workers), seed, warmup, failed)
        cover = publish_train(train, turns, digest, stage, root, results)
        report = dict(input=str(train), training_file=str(root / "train" / "train.1000ms.jsonl"),
                      rows=len(offsets)-1, requested=count, replaced=len(results),
                      unchanged=len(offsets)-1-len(results), skipped=failures,
                      model_sha256=SHA256, warmup_seconds=warmup, seed=seed,
                      grouping="languages" if turns else "writing_systems",
                      assigned=dict(Counter(r["group"] for r in results.values())), coverage=cover,
                      review_rms_ratio=REVIEW_RATIO, needs_review=sum(r["needs_review"] for r in results.values()))
        (stage / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if root.exists():
            raise FileExistsError(root)
        stage.rename(root)
    print(f"[完成] 共 {report['rows']:,} 行，替换 {len(results):,} 条，建议复核 {report['needs_review']:,} 条。"
          f"\n[覆盖] {cover}\n[训练集] {report['training_file']}", flush=True)
    return report


if __name__ == "__main__":
    build(TRAIN_JSONL, OUTPUT_ROOT, MODEL)
