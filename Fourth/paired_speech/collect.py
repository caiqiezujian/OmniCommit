"""Collect one Chinese speaker's WAV/transcript pairs without replacing files."""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def add_arguments(parser):
    parser.add_argument(
        "source_dir", type=Path, help="原始目录，递归匹配同目录同名 WAV 和 TXT/TEXT"
    )
    parser.add_argument("audio_dir", type=Path, help="集中存放 WAV 的目录")
    parser.add_argument(
        "--mode",
        choices=["plan", "copy", "move"],
        default="plan",
        help="默认 plan 只预览，copy 保留原音频，move 校验后移动，文本始终保留",
    )
    parser.add_argument(
        "--encoding", default="utf-8-sig", help="原文编码，例如 utf-8-sig 或 gb18030"
    )
    parser.add_argument(
        "--workers", type=int, default=32, help="并发检查和传输文件的线程数"
    )


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _text(path, encoding):
    value = path.read_text(encoding=encoding).strip()
    if not value or not any(c.isalnum() for c in value):
        raise ValueError("空文本或没有可朗读字符")
    if any(c in value for c in "<>\0\ufffd\ufeff"):
        raise ValueError("正文含保留尖括号、控制字符或异常编码字符")
    # Discard line layout without gluing together English words.
    value = re.sub(r"(?<=[a-zA-Z0-9])\n+(?=[a-zA-Z0-9])", " ", value)
    return value.replace("\n", "").replace("\t", " ")


def _files(root, ignored):
    def fail(error):
        raise error

    groups = defaultdict(lambda: ([], []))
    for folder, dirs, names in os.walk(root, onerror=fail):
        base = Path(folder)
        dirs[:] = sorted(d for d in dirs if base / d not in ignored)
        for name in sorted(names):
            path = base / name
            ext = path.suffix.lower()
            if ext in (".wav", ".txt", ".text"):
                groups[base, path.stem.casefold()][int(ext != ".wav")].append(path)
    return groups


def _scan(root, dest, work, previous):
    groups = _files(root, {dest, work})
    for row in previous:
        audio = Path(row["source_audio"])
        if not audio.resolve().is_relative_to(root) or audio.suffix.lower() != ".wav":
            raise ValueError("断点中的源路径无效")
        group = groups[audio.parent, audio.stem.casefold()][0]
        if audio not in group:
            # A previous move may already have removed the source.
            group.append(audio)
    issues, pairs = [], []
    for wavs, texts in groups.values():
        if len(wavs) != 1 or len(texts) != 1:
            issues.append(
                {
                    "files": list(map(str, wavs + texts)),
                    "error": "需恰好一个 WAV 和一个 TXT 或 TEXT",
                }
            )
        else:
            pairs.append((wavs[0], texts[0]))
    counts = Counter(p.stem.casefold() for p, _ in pairs)
    jobs, used = [], set()
    for wav, txt in sorted(pairs):
        key = hashlib.sha256(wav.relative_to(root).as_posix().encode()).hexdigest()[:24]
        suffix = "__" + key if counts[wav.stem.casefold()] > 1 else ""
        out = dest / (wav.stem + suffix + ".wav")
        if out.name.casefold() in used:
            issues.append({"files": [str(wav)], "error": f"输出文件重名 {out}"})
        used.add(out.name.casefold())
        jobs.append((key, wav, txt, out))
    if not groups:
        issues.append({"files": [str(root)], "error": "未找到 WAV 或文本"})
    return jobs, issues


def _inspect(job, encoding, resume, moving):
    import soundfile as sf

    key, src, txt, target = job
    try:
        if any(p.is_symlink() for p in (src, txt, target)):
            raise ValueError("不处理符号链接")
        if target.exists() and not resume:
            raise ValueError(f"目标已存在，禁止覆盖 {target}")
        wav = target if resume and moving and not src.exists() else src
        if not wav.is_file() or not txt.is_file():
            raise ValueError("音频或文本文件缺失")
        text = _text(txt, encoding)
        info = sf.info(str(wav))
        if (
            info.format not in {"WAV", "WAVEX", "RF64"}
            or info.frames < 1
            or info.samplerate < 1
        ):
            raise ValueError("非 WAV 或音频为空")
        with wav.open("rb") as f:
            header = f.read(8)
        size = int.from_bytes(header[4:], "little")
        if (
            header[:4] == b"RIFF"
            and size != 0xFFFFFFFF
            and size + 8 > wav.stat().st_size
        ):
            raise ValueError("WAV 长度小于文件头声明值")
        digest = _digest(wav)
        if wav != target and target.exists() and _digest(target) != digest:
            raise ValueError(f"断点目标与原音频不一致 {target}")
        return {
            "id": key,
            "audio": str(target),
            "source_audio": str(src),
            "source_text_path": str(txt),
            "text": text,
            "frames": info.frames,
            "sample_rate": info.samplerate,
            "duration_ms": round(info.frames * 1000 / info.samplerate),
            "audio_sha256": digest,
        }
    except (OSError, ValueError, RuntimeError) as e:
        return {"files": [str(src), str(txt)], "error": str(e)}


@contextmanager
def _staging_file(folder):
    with NamedTemporaryFile(dir=folder, delete=False) as fp:
        tmp = Path(fp.name)
    try:
        yield tmp
    finally:
        tmp.unlink(missing_ok=True)


def _publish_new(tmp, path):
    """Publish without clobbering a file, including on mounts without hard links."""
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise
    except OSError:
        # Some NAS mounts do not implement link(2). Exclusive creation still
        # prevents a concurrent writer from losing a file. No source WAV is
        # removed until the entire batch has been published and verified.
        with tmp.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        if _digest(path) != _digest(tmp):
            raise ValueError(f"写入后内容不一致 {path}")


def _write(path, data, *, exclusive=False):
    with _staging_file(path.parent) as tmp:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if exclusive:
            _publish_new(tmp, path)
        else:
            tmp.replace(path)


def _jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def _deliver(row, moving):
    src, dst = Path(row["source_audio"]), Path(row["audio"])
    if dst.exists():
        if dst.is_symlink() or _digest(dst) != row["audio_sha256"]:
            raise ValueError(f"目标音频已改变 {dst}")
        return
    if moving:
        try:
            os.link(src, dst)
            return
        except FileExistsError:
            raise
        except OSError:
            pass  # Cross-device move. Verify a local copy before publishing.
    with _staging_file(dst.parent) as tmp:
        with src.open("rb") as reader, tmp.open("wb") as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        if _digest(tmp) != row["audio_sha256"]:
            raise ValueError(f"复制校验失败 {src}")
        shutil.copymode(src, tmp)
        _publish_new(tmp, dst)


def _release(row):
    src, dst = Path(row["source_audio"]), Path(row["audio"])
    if src.exists():
        if src.is_symlink() or dst.is_symlink() or _digest(dst) != row["audio_sha256"]:
            raise ValueError(f"目标音频变动，保留源文件 {src}")
        if not src.samefile(dst) and _digest(src) != row["audio_sha256"]:
            raise ValueError(f"源音频变动，保留源文件 {src}")
        src.unlink()


def _parallel(pool, func, inputs, label):
    results = []
    for n, item in enumerate(pool.map(func, inputs), 1):
        if n % 500 == 0 or n == len(inputs):
            print(f"[{label}] {n:,}/{len(inputs):,}", flush=True)
        if item is not None:
            results.append(item)
    return results


def run(args):
    root, dest, work = (
        p.expanduser().resolve()
        for p in (args.source_dir, args.audio_dir, args.work_dir)
    )
    if not root.is_dir() or root.is_relative_to(dest) or work in (root, dest):
        raise ValueError(
            "请检查源目录，源目录、输出目录、工作目录需分开，源目录不能在输出目录内"
        )
    if not 1 <= args.workers <= 128:
        raise ValueError("--workers 需为 1 到 128")
    try:
        encoding = codecs.lookup(args.encoding).name
    except LookupError as e:
        raise ValueError(f"未知文本编码 {args.encoding}") from e
    work.mkdir(parents=True, exist_ok=True)
    checkpoint, output = work / "collect_job.json", work / "pairs.jsonl"
    previous = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else None
    mode = previous["mode"] if previous and args.mode == "plan" else args.mode
    config = {
        "source": str(root),
        "audio": str(dest),
        "mode": mode,
        "encoding": encoding,
    }
    if previous and any(previous[k] != v for k, v in config.items()):
        raise ValueError("断点目录、编码或模式不一致，请核对工作目录")
    if output.exists() and not previous:
        raise ValueError(f"目标已存在且缺少断点 {output}")
    jobs, issues = _scan(root, dest, work, previous["rows"] if previous else [])
    moving = mode == "move"
    print(f"[配对] 找到 {len(jobs):,} 对，开始检查原文、音频及目标路径", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        checks = _parallel(
            pool,
            lambda job: _inspect(job, encoding, bool(previous), moving),
            jobs,
            "检查",
        )
        for row in checks:
            (issues if "error" in row else rows).append(row)
        data = _jsonl(rows)
        failures = work / "collect_issues.jsonl"
        _write(failures, _jsonl(issues))
        _write(work / "collect_plan.jsonl", data)
        if issues:
            raise ValueError(
                f"发现 {len(issues):,} 个问题，本次未移动文件，请查看 {failures}"
            )
        unsupported = sum(
            r["frames"] * 25 < r["sample_rate"] or r["frames"] > 300 * r["sample_rate"]
            for r in rows
        )
        if unsupported:
            print(
                f"[时长] {unsupported:,} 条超出 40 毫秒至 300 秒，仍整理，后续对齐会列入复核。"
            )
        if previous and previous["rows"] != rows:
            raise ValueError("原文、音频或配对清单与断点不一致，本次未移动文件")
        if output.exists():
            if output.read_bytes() != data or any(
                not Path(r["audio"]).is_file() for r in rows
            ):
                raise ValueError(f"已有清单或目标音频与断点不一致 {output}")
            print(f"[复用] 已核对 {len(rows):,} 条，清单 {output}", flush=True)
            return
        if args.mode == "plan":
            print(
                f"[预览] 未移动 WAV，请检查 {work / 'collect_plan.jsonl'}", flush=True
            )
            return
        dest.mkdir(parents=True, exist_ok=True)
        if not previous:
            _write(
                checkpoint,
                json.dumps(dict(config, rows=rows), ensure_ascii=False).encode(),
                exclusive=True,
            )
        # Defer all source removals until the entire transfer succeeds.
        _parallel(pool, lambda row: _deliver(row, moving), rows, "集中音频")
        if moving:
            _parallel(pool, _release, rows, "确认移动")
        _write(output, data, exclusive=True)
    print(f"[完成] {len(rows):,} 条，原文本保留，清单 {output}", flush=True)
