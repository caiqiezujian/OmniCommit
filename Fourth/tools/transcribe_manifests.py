"""Evaluate Fourth streaming ASR and write plain transcripts to per-language JSON or JSONL manifests."""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from functools import partial
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.batch_backend import BatchBackend
from fourth_asr.protocol import WAIT
# These names are also imported by the existing raw WAV and VID evaluation tools.
from fourth_asr.raw_manifest_inference import ManifestVLLMBackend, decode_pass, load_model, transcript_body
from fourth_asr.service_session import FourthStreamOptions
from fourth_asr.web_eval_settings import DEFAULT_WEB_CONFIG, load_web_settings
from fourth_asr.web_file_transcription import iter_web_file_turns


ROOT = Path("/data/yb/Code/OmniCommit/datasets/all_audios")
FIELD = "OmniCommit_Fourth"
MANIFEST_NAME = None
LANGUAGES = "ar de en es fr it ja ko pt ru th zh".split()
SAVE_EVERY = 20


def wav_basename(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def read_retry_list(path):
    """Read tab-separated language, original zero-based manifest index and WAV name."""
    targets = {}
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_no} 需要用制表符分隔的语种、原行号和 WAV 文件名")
            lang, row_no, name = fields
            if (not re.fullmatch(r"[a-z]{2,3}", lang) or not re.fullmatch(r"[0-9]+", row_no)
                    or not name.lower().endswith(".wav") or wav_basename(name) != name):
                raise ValueError(f"{path}:{line_no} 无效的补跑记录")
            targets.setdefault(lang, {}).setdefault(name, set()).add(int(row_no))
    return targets


def match_retry_rows(rows, lang, targets, *, on_unmatched=None):
    """Follow unique WAVs across manifest reorderings; disambiguate duplicates by logged index."""
    positions = {name: set() for name in targets}
    for i, row in enumerate(rows):
        audio = row.get("audio") if isinstance(row, dict) else None
        if isinstance(audio, str):
            name = wav_basename(audio)
            if name in positions:
                positions[name].add(i)

    indices = []
    unresolved = 0
    for name, logged in targets.items():
        found = positions[name]
        if len(found) == len(logged) == 1:
            indices.extend(found)
            continue
        indices.extend(found & logged)
        missing = logged - found
        if missing:
            unresolved += len(missing)
            print(f"[ERROR] {lang}/{name} 无法确认原行 {sorted(missing)}，当前同名行 {sorted(found)}",
                  file=sys.stderr, flush=True)
            if on_unmatched is not None:
                for i in sorted(missing):
                    on_unmatched(i, name, sorted(found))
    return sorted(indices), unresolved


def transcribe(row, directory, decode_file, trace):
    audio = row.get("audio")
    if not isinstance(audio, str):
        raise ValueError(f"audio 必须是 WAV 路径，实际为 {audio!r}")
    name = wav_basename(audio)
    if not name or not name.lower().endswith(".wav"):
        raise ValueError(f"无效的 WAV 路径: {row['audio']!r}")
    path = directory / "splited_audios" / name
    trace.update(stage="open_wav", wav_path=str(path))
    if not path.is_file():
        raise FileNotFoundError(path)
    return decode_file(path, trace=trace)


def resolve_manifest(directory, manifest_name):
    if manifest_name is not None:
        path = directory / manifest_name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    paths = [directory / name for name in ("splited_manifest.json", "splited_manifest.jsonl")]
    present = [path for path in paths if path.is_file()]
    if not present:
        raise FileNotFoundError(f"{directory}: 缺少 splited_manifest.json 或 splited_manifest.jsonl")
    if len(present) > 1:
        raise ValueError(f"{directory}: 两个清单都存在，请用 MANIFEST_NAME 选择要写入的文件")
    return present[0]


@dataclass(frozen=True)
class UnparsedLine:
    raw: str
    error: str = ""


def reject_constant(value):
    raise ValueError(f"无效的 JSON 数值: {value}")


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".json":
            rows = json.load(source, parse_constant=reject_constant)
            if not isinstance(rows, list):
                raise ValueError("manifest 顶层必须是 JSON 数组")
            return rows
        rows = []
        for line in source:
            if not line.strip():
                rows.append(UnparsedLine(line))
                continue
            try:
                rows.append(json.loads(line, parse_constant=reject_constant))
            except ValueError as exc:
                # Preserve the physical line and its zero-based index for later retries.
                rows.append(UnparsedLine(line, str(exc)))
        return rows


def save_manifest(path, rows):
    # Replace only after the full checkpoint has been written in its original format.
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=path.name + ".", delete=False) as out:
            temp = Path(out.name)
            if path.suffix.lower() == ".jsonl":
                for row in rows:
                    if isinstance(row, UnparsedLine):
                        out.write(row.raw)
                    else:
                        out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(rows, out, ensure_ascii=False, indent=2, allow_nan=False)
                out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        temp.chmod(path.stat().st_mode & 0o777)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def transcribe_attempt(row, directory, decode_file, number, workers):
    trace = {"attempt": number, "concurrent_wavs": workers, "stage": "resolve_audio",
             "completed_turns": 0, "wait_replies": 0, "empty_direct_replies": 0,
             "emitted_chars": 0, "last_replies": []}
    try:
        text = transcribe(row, directory, decode_file, trace)
    except Exception as exc:
        cause = exc
        while cause.__cause__ is not None:
            cause = cause.__cause__
        partial = exc.text if isinstance(exc, InterruptedWebTranscript) else None
        trace.update(status="partial_error" if partial else "error", error_type=type(cause).__name__, error=str(exc))
        return partial, trace
    if text.strip():
        trace["status"] = "partial_gap" if trace.get("gap_turns") else "ok"
        return text, trace
    if trace.get("gap_turns"):
        trace["status"] = "decode_gap"
    elif trace.get("gated_turns") == trace["completed_turns"] and trace["completed_turns"]:
        trace["status"] = "silence_gated"
    elif trace["wait_replies"] and trace["wait_replies"] + trace.get("gated_turns", 0) == trace["completed_turns"]:
        trace["status"] = "all_wait"
    else:
        trace["status"] = "empty_transcript"
    return None, trace


def write_failure(report, context, **details):
    report.write(json.dumps({**context, **details}, ensure_ascii=False, allow_nan=False) + "\n")
    report.flush()


def iter_attempts(indices, workers, attempt):
    # Keep the single-request web backend and all its calls on its owner thread.
    if workers == 1:
        for index in indices:
            yield index, attempt(index)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(attempt, index): index for index in indices}
        try:
            for job in as_completed(jobs):
                yield jobs.pop(job), job.result()
        finally:
            for job in jobs:
                job.cancel()


def run_rows(path, rows, indices, field, decode_file, batch_size, context, report):
    """Finish a pass before starting the next one. The enclosing manifest lock covers all three."""
    lang = context["language"]
    attempts = {}
    partials = {}
    limits = (batch_size, max(1, batch_size // 2), 1)
    failed = 0
    started = time.monotonic()
    completed_audio_seconds = 0.
    stream_step_seconds = 0.
    for number, limit in enumerate(limits, 1):
        if not indices:
            break
        workers = min(limit, len(indices))
        print(f"[{lang}] 第 {number}/3 遍，待识别 {len(indices)}，并发 WAV {workers}", flush=True)
        pending = []
        dirty = succeeded = 0

        def attempt(i):
            return transcribe_attempt(rows[i], path.parent, decode_file, number, workers)

        try:
            for done, (i, (text, trace)) in enumerate(iter_attempts(indices, workers, attempt), 1):
                if trace["status"] == "ok":
                    partials.pop(i, None)
                    rows[i][field] = text
                    succeeded += 1
                    completed_audio_seconds += trace.get("duration_seconds", 0.)
                    stream_step_seconds += trace.get("stream_step_seconds", 0.)
                    dirty += 1
                    previous = attempts.pop(i, [])
                    if previous:
                        last = previous[-1]
                        print(f"[恢复] {lang}[{i}] {rows[i]['audio']!r} 第 {number} 遍，"
                              f"上次={last.get('error', last['status'])}", flush=True)
                else:
                    if text is not None:
                        partials[i] = (text, number)
                    history = attempts.setdefault(i, [])
                    history.append(trace)
                    reason = trace.get("error", trace["status"])
                    if number < len(limits):
                        pending.append(i)
                        print(f"[待重试] {lang}[{i}] 第 {number} 遍：{reason}", flush=True)
                    else:
                        audio = rows[i].get("audio")
                        kept_text, kept_attempt = partials.pop(i, ("", None))
                        kind = "partial_transcript" if kept_attempt else "transcription"
                        write_failure(report, context, kind=kind, index=i, audio=audio,
                                      attempts=history, retained_attempt=kept_attempt)
                        rows[i][field] = kept_text
                        dirty += 1
                        failed += 1
                        del attempts[i]
                        outcome = f"保留第 {kept_attempt} 遍已提交正文" if kept_attempt else "无正文"
                        print(f"[ERROR] {lang}[{i}] {audio!r} 三遍未完整：{reason}，{outcome}",
                              file=sys.stderr, flush=True)
                if dirty >= SAVE_EVERY:
                    save_manifest(path, rows)
                    dirty = 0
                if done % SAVE_EVERY == 0 or done == len(indices):
                    print(f"[{lang}] 第 {number} 遍 {done}/{len(indices)}，成功 {succeeded}", flush=True)
        finally:
            if dirty:
                save_manifest(path, rows)
        indices = sorted(pending)
    elapsed = time.monotonic() - started
    if completed_audio_seconds > 0 and elapsed > 0:
        print(f"[{lang}] 完整成功音频 {completed_audio_seconds:.1f} s，"
              f"处理耗时 {elapsed:.1f} s（含重试和写盘），吞吐 {completed_audio_seconds / elapsed:.2f}× 实时",
              flush=True)
        if batch_size == 1 and stream_step_seconds:
            print(f"[{lang}] 其中完整成功录音的逐轮推理耗时 {stream_step_seconds:.1f} s", flush=True)
    return failed


def needs_transcript(value):
    if isinstance(value, str):
        return not transcript_body(value)
    if isinstance(value, (list, dict)):
        return not value
    return value is None


def evaluate(root, field, languages, open_decoder, batch_size, run_info, *,
             retry_targets=None, manifest_name=None, resume=False):
    if field in {"audio", "text", "language", "source", "entities", "zh_translation", "en_translation"} or not field.strip():
        raise ValueError("请指定用于模型转录的新字段名")
    if manifest_name is not None and (wav_basename(manifest_name) != manifest_name
                                      or Path(manifest_name).suffix.lower() not in {".json", ".jsonl"}):
        raise ValueError("MANIFEST_NAME 必须是语种目录内的 .json 或 .jsonl 文件名")
    decode_file = None
    failures = 0
    if retry_targets is not None:
        languages = [lang for lang in languages if lang in retry_targets]
        disabled = sorted(retry_targets.keys() - set(languages))
        if disabled:
            print(f"[补跑] 配置未启用的名单语种: {', '.join(disabled)}", flush=True)
        count = sum(len(indices) for lang in languages for indices in retry_targets[lang].values())
        print(f"[补跑] 名单共 {count} 条，结果字段 {field}", flush=True)
    # One report for all languages in this invocation. Another checkpoint or a
    # targeted rerun must never truncate a previous run's diagnostics.
    prefix = f"failed-{quote(field, safe='')}-{datetime.now():%Y%m%d-%H%M%S}-"
    with ExitStack() as resources:
        with tempfile.NamedTemporaryFile("w", dir=root, prefix=prefix, suffix=".jsonl", delete=False,
                                         encoding="utf-8", errors="backslashreplace") as report:
            print(f"[失败清单] {report.name}", flush=True)
            for lang in languages:
                directory = Path(root) / lang
                context = dict(run_info, language=lang, directory=str(directory), field=field, batch_size=batch_size)
                try:
                    path = resolve_manifest(directory, manifest_name)
                except (OSError, ValueError) as exc:
                    write_failure(report, context, kind="manifest", error=str(exc), attempts=[])
                    print(f"[ERROR] {lang}: {exc}", file=sys.stderr, flush=True)
                    failures += 1
                    continue
                context["manifest"] = str(path)
                with FileLock(str(path) + ".lock"):
                    try:
                        rows = read_manifest(path)
                    except (OSError, ValueError) as exc:
                        write_failure(report, context, kind="manifest", error=str(exc), attempts=[])
                        print(f"[ERROR] {path}: {exc}", file=sys.stderr, flush=True)
                        failures += 1
                        continue
                    candidates = range(len(rows))
                    if retry_targets is not None:
                        def report_unmatched(i, name, found):
                            write_failure(report, context, kind="unmatched_target", index=i, audio=name,
                                          matching_indices=found, error="无法定位补跑名单中的原记录", attempts=[])

                        candidates, unresolved = match_retry_rows(rows, lang, retry_targets[lang],
                                                                  on_unmatched=report_unmatched)
                        failures += unresolved
                    indices = []
                    already_filled = 0
                    for i in candidates:
                        row = rows[i]
                        if isinstance(row, UnparsedLine):
                            if row.error:
                                write_failure(report, context, kind="invalid_record", index=i,
                                              error=row.error, attempts=[])
                                print(f"[ERROR] {lang}[{i}] JSONL 解析失败: {row.error}", file=sys.stderr, flush=True)
                                failures += 1
                            continue
                        if not isinstance(row, dict):
                            write_failure(report, context, kind="invalid_record", index=i,
                                          error="记录必须是 JSON 对象", attempts=[])
                            print(f"[ERROR] {lang}[{i}] 记录必须是 JSON 对象", file=sys.stderr, flush=True)
                            failures += 1
                            continue
                        if resume and not needs_transcript(row.get(field)):
                            already_filled += 1
                            continue
                        indices.append(i)
                    scope = "总计" if retry_targets is None else "名单匹配"
                    kept = f"，已有结果跳过 {already_filled}" if resume else ""
                    print(f"[{lang}] {scope} {len(candidates)}{kept}，待识别 {len(indices)}", flush=True)
                    if not indices:
                        continue
                    if decode_file is None:
                        decode_file = resources.enter_context(open_decoder())
                    failures += run_rows(path, rows, indices, field, decode_file, batch_size, context, report)
            print(f"[失败清单] {report.name}（{failures} 条）", flush=True)
    return failures


def run(root, field, languages, make_backend, batch_size, chunk_ms, window_seconds, discard_seconds,
        *, retry_targets=None, manifest_name=None, resume=False, model_path=None):
    """Compatibility entry for callers explicitly providing a raw scoring backend."""
    options = FourthStreamOptions(protocol="speaker", number_format="normalized",
                                 chunk_seconds=chunk_ms / 1000, context_policy="window",
                                 window_seconds=window_seconds, discard_seconds=discard_seconds,
                                 enable_recovery=False)

    @contextmanager
    def open_reader():
        with closing(BatchBackend(make_backend, max_batch_size=batch_size)) as backend:
            yield partial(decode_pass, backend=backend, options=options, chunk_ms=chunk_ms)

    info = dict(mode="raw", chunk_ms=chunk_ms, window_seconds=window_seconds, discard_seconds=discard_seconds,
                model=str(model_path) if model_path is not None else None)
    return evaluate(root, field, languages, open_reader, batch_size, info, retry_targets=retry_targets,
                    manifest_name=manifest_name, resume=resume)


class InterruptedWebTranscript(Exception):
    def __init__(self, text, cause):
        super().__init__(str(cause))
        self.text = text


def web_transcript(path, *, backend, settings, trace):
    pieces = []
    paragraph_break = False
    trace.update(gated_turns=0, primary_text_turns=0, recovery_attempts=0, recovery_accepted=0,
                 gap_turns=0, gaps=[])
    with closing(iter_web_file_turns(path, backend, settings.options, ffmpeg=settings.ffmpeg, trace=trace,
                                     silence_detector=settings.new_silence_detector())) as turns:
        while True:
            try:
                event = next(turns)
            except StopIteration:
                break
            except Exception as exc:
                # The browser retains all text it displayed before a later turn failed.
                committed = "".join(pieces)
                if committed.strip():
                    raise InterruptedWebTranscript(committed, exc) from exc
                raise
            gate = event.get("silence_gate", {}).get("decision")
            gated = gate in ("skip", "end_quiet")
            recovery = event.get("recovery", {})
            if recovery and recovery["status"] != "accepted":
                trace["last_unsuccessful_recovery"] = dict(turn=event["turn"], status=recovery["status"],
                                                           reason=recovery.get("reason"),
                                                           start_seconds=recovery.get("start_seconds"),
                                                           end_seconds=recovery.get("end_seconds"))
            if gate == "bypass_error":
                trace["silence_gate_error"] = dict(turn=event["turn"], error=event["silence_gate"].get("error"))
            primary = None if gated else event.get("primary_text", event["text"])
            trace["completed_turns"] += 1
            trace["gated_turns"] += int(gated)
            trace["wait_replies"] += int(primary == WAIT)
            trace["recovery_attempts"] += int(bool(recovery))
            trace["recovery_accepted"] += int(recovery.get("status") == "accepted")
            trace["primary_text_turns"] += int(event["action"] == "DIRECT" and recovery.get("status") != "accepted")
            trace["emitted_chars"] += len(event["display_text"])
            trace["last_replies"].append(dict(turn=event["turn"], event=event["event"], end_seconds=event["end_seconds"],
                                              action=event["action"], primary=primary[:200] if primary else None,
                                              silence_gate=gate, recovery=recovery.get("status")))
            del trace["last_replies"][:-4]
            gap = event.get("truncation", {})
            if gap.get("status") == "gap":
                trace["gap_turns"] += 1
                trace["gaps"].append(dict(turn=event["turn"], start_seconds=gap["source_start_seconds"],
                                          end_seconds=gap["source_end_seconds"]))
                paragraph_break = True
            if event["action"] == "DIRECT":
                for part in event["transcript_parts"]:
                    if pieces and (paragraph_break or part["speaker_change"]):
                        pieces.append("\n")
                    pieces.append(part["text"])
                    paragraph_break = False
    return "".join(pieces)


def main(argv=None, *, fill_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="包含各语种目录的测试集根目录")
    parser.add_argument("--field", default=FIELD, help="保存网页转录正文的清单字段")
    parser.add_argument("--web-config", type=Path, default=DEFAULT_WEB_CONFIG, help="与第四版网页共用的 Bash 配置")
    parser.add_argument("--gpu-ids", help="覆盖可见 GPU 编号，例如 0；张量并行度仍由网页配置决定")
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES, help="要评测的语种目录")
    parser.add_argument("--batch-size", type=int, default=1, help="同一引擎并行推理的 WAV 数，默认 1")
    parser.add_argument("--retry-list", type=Path, help="仅重新转录 TSV 名单中匹配的 WAV")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fill-missing", "--resume", dest="fill_missing", action="store_true",
                       help="只推理目标字段缺失或无正文的记录")
    if not fill_only:
        modes.add_argument("--overwrite", dest="fill_missing", action="store_false",
                           help="重新推理全部选中记录并覆盖目标字段（默认）")
    parser.set_defaults(fill_missing=fill_only)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size 必须是正整数")
    languages = list(dict.fromkeys(args.languages))
    targets = read_retry_list(args.retry_list) if args.retry_list is not None else None
    settings = load_web_settings(args.web_config, gpu_ids=args.gpu_ids, disable_recovery=True)
    if args.batch_size > 1 and settings.args.backend != "vllm":
        parser.error("多 WAV 合批需要 vLLM；其他后端使用 --batch-size 1")
    settings.args.max_batch_size = args.batch_size
    if not shutil.which(settings.ffmpeg):
        parser.error(f"网页文件转录需要 FFmpeg，无法找到 {settings.ffmpeg}")
    opts = settings.options
    info = dict(mode="web_file", write_mode="fill_missing" if args.fill_missing else "overwrite",
                config=str(args.web_config.resolve()), model=str(settings.model_path),
                gpu_ids=settings.gpu_ids, protocol=opts.protocol, backend=settings.args.backend,
                dtype=settings.args.dtype, tensor_parallel_size=settings.args.tensor_parallel_size,
                max_new_tokens=settings.args.max_new_tokens, max_context_tokens=settings.args.max_context_tokens,
                prefix_caching=settings.args.enable_prefix_caching, number_format=opts.number_format,
                chunk_ms=settings.args.chunk_ms, context_policy=opts.context_policy,
                window_seconds=opts.window_seconds, discard_seconds=opts.discard_seconds,
                enable_recovery=opts.enable_recovery, recovery_voiced_seconds=opts.recovery_voiced_seconds,
                recovery_overlap_seconds=opts.recovery_overlap_seconds, recovery_window_seconds=opts.recovery_window_seconds,
                silero_quiet_threshold=settings.args.silero_quiet_threshold,
                silero_vad_model=str(settings.args.silero_vad_model) if settings.args.silero_vad_model else None)
    print(f"[Fourth 网页文件推理] root={args.root} field={args.field} batch={args.batch_size} "
          + json.dumps(info, ensure_ascii=False), flush=True)

    @contextmanager
    def open_reader():
        backend = (settings.make_backend() if args.batch_size == 1
                   else BatchBackend(settings.make_backend, max_batch_size=args.batch_size))
        try:
            yield partial(web_transcript, backend=backend, settings=settings)
        finally:
            if isinstance(backend, BatchBackend):
                print(f"[模型批次] 实际最大批量 {backend.stats()['largest_batch']}", flush=True)
            if hasattr(backend, "close"):
                backend.close()

    failed = evaluate(args.root, args.field, languages, open_reader, args.batch_size, info, retry_targets=targets,
                      manifest_name=MANIFEST_NAME, resume=args.fill_missing)
    print(f"结束。处理失败数: {failed}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
