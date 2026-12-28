"""Independent ASR evidence and language-specific alignment on the original sample clock."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path
import re
import unicodedata

import numpy as np

from . import records, ctc, phrase_timing, joint_qwen
from .batching import RATE, BatchLimits, ExhaustedOOM, Stage, audio_batches as _audio_batches
from .boundary import LOCAL_PAD_MS, inspect_switches
from .performance import Performance

QWEN = dict(zh="Chinese", yue="Cantonese", en="English", fr="French", de="German",
            it="Italian", ja="Japanese", ko="Korean", pt="Portuguese", ru="Russian", es="Spanish")
NAMES = {**QWEN, **dict(ar="Arabic", th="Thai", vi="Vietnamese", id="Indonesian", tr="Turkish",
                          hi="Hindi", ms="Malay", nl="Dutch", sv="Swedish", da="Danish", fi="Finnish",
                          pl="Polish", cs="Czech", fil="Filipino", fa="Persian", el="Greek",
                          hu="Hungarian", mk="Macedonian", ro="Romanian")}


def read_audio(row, root, *, with_clock=False):
    import soundfile as sf

    paths = row.get("audios") or [row.get("audio")]
    if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str) or not paths[0]:
        raise ValueError("expected a single recording")
    path = Path(root) / paths[0]
    with sf.SoundFile(str(path)) as stream:
        sr, frames = stream.samplerate, stream.frames
        if not sr or not 0 < frames <= 300 * sr:
            raise ValueError(f"invalid audio length or longer than 300 s: {path}")
        data = stream.read(dtype="float32", always_2d=True)
    if len(data) != frames or not np.isfinite(data).all():
        raise ValueError(f"truncated or non-finite audio: {path}")
    x = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
    if sr != RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g)
    if len(x) < RATE // 25:
        raise ValueError("recording shorter than 40 ms")
    if not np.any(x):
        raise ValueError("zero signal")
    duration = round(frames * 1000 / sr)
    return (x, duration, frames, sr) if with_clock else (x, duration)


def _raw_times(data):
    # Defer the official fix until we know the exact phrase boundaries. The
    # original strict workflow always audits the unmodified model output.
    return data.tolist()


def _milliseconds(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not np.isfinite(seconds):
        raise ValueError("invalid model timestamp")
    return round(seconds * 1000)


class Models:
    def __init__(self, args, device):
        import torch
        from qwen_asr import Qwen3ForcedAligner
        if device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("当前进程无法使用 CUDA，请检查 --gpus 和 PyTorch")
        if device != "cpu":
            torch.cuda.set_device(0)
        dtype = torch.float32 if device == "cpu" else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        self.limits = BatchLimits.from_args(args)
        self.budget = self.limits.seconds * RATE
        policy = getattr(args, "alignment_policy", None)
        self.native = phrase_timing.is_native(policy)
        self.metrics = Performance(device, torch, asr=not self.native)
        self.align_stage = Stage("Aligner", self.metrics)
        self.ctc_stage = Stage("CTC", self.metrics)
        options = dict(dtype=dtype, device_map=device, local_files_only=True)
        if not self.native:
            from qwen_asr import Qwen3ASRModel
            self.asr_stage = Stage("ASR", self.metrics)
            self.asr = Qwen3ASRModel.from_pretrained(str(args.asr_model), **options,
                        max_inference_batch_size=self.limits.asr, max_new_tokens=2048)
        self.fa = Qwen3ForcedAligner.from_pretrained(str(args.align_model), **options)
        self.timestamp_fix = None
        self.bounded = policy == phrase_timing.BOUNDED
        if policy in (phrase_timing.POLICY, phrase_timing.BOUNDED):
            self.timestamp_fix = self.fa.aligner_processor.fix_timestamp
            if not callable(self.timestamp_fix):
                raise RuntimeError("当前 qwen-asr 缺少 fix_timestamp，无法执行短语时间校正")
        if self.native:
            if not callable(getattr(self.fa.aligner_processor, "parse_timestamp", None)):
                raise RuntimeError("当前 qwen-asr 缺少原生 parse_timestamp")
        else:
            self.fa.aligner_processor.fix_timestamp = _raw_times
        self.ctc = ctc.CTCAligner(str(args.ctc_model), device) if args.ctc_model else None

    def transcribe(self, wavs):
        def infer(part):
            rows = self.asr.transcribe(audio=[(x, RATE) for x in part], language=None)
            return [(r.language or "", r.text or "") for r in rows]
        return _audio_batches(wavs, infer, self.limits.asr, len, self.budget, stage=self.asr_stage)

    def align_joint(self, batch):
        return joint_qwen.align(self, batch, native=self.native)

    def align(self, batch):
        def infer(part):
            rows = self.fa.align(audio=[(x, RATE) for x, _, _ in part],
                                 text=[txt for _, txt, _ in part],
                                 language=[QWEN[lang] for _, _, lang in part])
            return [[dict(text=w.text, start_ms=_milliseconds(w.start_time),
                          end_ms=_milliseconds(w.end_time)) for w in row.items] for row in rows]
        def infer_ctc(part):
            # The MMS backend is single-clip. Share OOM isolation and timing.
            samples, text, lang = part[0]
            try:
                return [self.ctc.align(samples, text, lang)]
            except (ValueError, OSError, KeyError) as exc:
                raise ValueError(f"{lang} CTC: {exc}") from exc

        qids = [i for i, (_, _, lang) in enumerate(batch) if lang in QWEN]
        out = [None] * len(batch)
        predictions = _audio_batches([batch[i] for i in qids], infer, self.limits.align,
                                     lambda item: len(item[0]), self.budget, stage=self.align_stage)
        for i, value in zip(qids, predictions):
            out[i] = value
        cids = sorted((i for i, (_, _, lang) in enumerate(batch) if lang not in QWEN),
                      key=lambda i: batch[i][2])
        for i in cids:
            lang = batch[i][2]
            if not self.ctc or not ctc.supports(lang):
                out[i] = ValueError(f"no local CTC aligner configured for {lang}")
                continue
            out[i], = _audio_batches([batch[i]], infer_ctc, 1, lambda item: len(item[0]),
                                     self.budget, stage=self.ctc_stage)
        return out


def key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def reading(unit):
    """Do not let an unrelated old alignment_text validate itself against ASR."""
    text, spoken = unit["text"], unit.get("alignment_text")
    if not spoken or key(text) == key(spoken):
        return text
    visible, voice = _letters(text), _letters(spoken)
    for op, i, j, a, b in SequenceMatcher(None, visible, voice, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if (op != "replace" or not visible[i:j].isdecimal()
                or not re.fullmatch("[零〇一二两三四五六七八九十百千万亿兆幺点]+", voice[a:b])):
            return text
    return spoken


def score(expected, actual):
    """Normalized edit similarity for audit. Never use a fuzzy match to assign times."""
    if not expected or not actual:
        return 0.0
    if expected == actual:
        return 1.0
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        # Same metric on small CPU-only installations.
        prev = list(range(len(actual) + 1))
        for i, a in enumerate(expected, 1):
            cur = [i]
            for j, b in enumerate(actual, 1):
                cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (a != b)))
            prev = cur
        return 1 - prev[-1] / max(len(expected), len(actual))
    return Levenshtein.normalized_similarity(expected, actual)


def evidence(units, prediction, threshold, local):
    if isinstance(prediction, ExhaustedOOM):
        return dict(error=str(prediction)), "oom"
    if isinstance(prediction, ValueError):
        return dict(error=str(prediction)), "asr_failed"
    language, hypothesis = prediction
    alternatives = {key("".join(u["text"] for u in units)), key("".join(map(reading, units)))}
    observed = key(hypothesis)
    best = max(score(t, observed) for t in alternatives)
    result = dict(language=language, text=hypothesis, similarity=round(best, 4))
    langs = {u["lang"] for u in units}
    if len(langs) == 1:
        lang = next(iter(langs))
        detected = set(re.findall("[a-z]+", language.lower()))
        if not {lang, NAMES.get(lang, lang).lower()}.intersection(detected):
            return result, "language_mismatch"
    if not observed or best < threshold or (local and min(map(len, alternatives)) < 5 and best < 1):
        return result, "text_mismatch"
    return result, None


def _letters(text):
    return "".join(c for c in text if c.isalnum())


def project(unit, tokens):
    """Return EXACT slices of display text. A changed spoken numeral stays indivisible."""
    display = unit["text"]
    spoken = _letters(reading(unit))
    positions = [i for i, ch in enumerate(display) if ch.isalnum()]
    visible = "".join(display[i] for i in positions)
    if not visible or not spoken or not tokens:
        raise ValueError("empty lexical content")
    if visible == spoken:
        ends = {i: i for i in range(1, len(visible) + 1)}
    else:
        # Admit only matched edges of an annotated alternate reading. No synthetic
        # timestamps inside a many-to-many display/spoken substitution.
        ends = {}
        for op, i, j, a, b in SequenceMatcher(None, visible, spoken, autojunk=False).get_opcodes():
            if op == "equal":
                ends.update((k, i+k-a) for k in range(a+1, b+1))
            elif op == "replace" and any(c.isdigit() for c in visible[i:j]):
                ends[b] = j
            else:
                # A non-numeric pronunciation variant is safe only as an atomic span.
                ends = {len(spoken): len(visible)}
                break
    words = []
    cursor = raw = 0
    start = tokens[0]["start_ms"]
    for i, t in enumerate(tokens):
        cursor += len(_letters(t["text"]))
        if cursor not in ends:
            continue
        n = ends[cursor]
        end = len(display) if n == len(positions) else positions[n]
        # Attach an opening quote/bracket to the following word.
        while end < len(display) and end > raw and display[end-1] in "“‘「『（([":
            end -= 1
        words.append(dict(text=display[raw:end], start_ms=start, end_ms=t["end_ms"]))
        raw = end
        if i + 1 < len(tokens):
            start = tokens[i + 1]["start_ms"]
    if raw != len(display) or "".join(w["text"] for w in words) != display:
        raise ValueError("incomplete display mapping")
    return words


def project_run(units, tokens, left, right, *, fix=None, trace=None, bounded=False):
    if isinstance(tokens, ValueError):
        raise tokens
    seq, previous, irregular = [], left, False
    for t in tokens:
        if (not isinstance(t, dict) or not isinstance(t.get("text"), str)
                or type(t.get("start_ms")) is not int or type(t.get("end_ms")) is not int):
            raise ValueError("invalid word or time type")
        a, b = left + t["start_ms"], left + t["end_ms"]
        if not previous <= a < b <= right or a < left:
            if fix is None or not _letters(t["text"]):
                raise ValueError(f"non-monotone, zero-length or out-of-range prediction {a}..{b} ms "
                                 f"(previous end {previous}, window {left}..{right})")
            irregular = True
        previous = b
        if _letters(t["text"]):
            seq.append(dict(text=t["text"], start_ms=a, end_ms=b))
    cursor, parts = 0, []
    for u in units:
        expected = _letters(reading(u))
        first, got = cursor, ""
        while len(got) < len(expected) and cursor < len(seq):
            got += _letters(seq[cursor]["text"])
            cursor += 1
        if expected != got:
            raise ValueError("forced alignment words do not exactly cover the reference")
        parts.append(seq[first:cursor])
    if cursor != len(seq):
        raise ValueError("unexpected trailing alignment tokens")
    if irregular:
        parts = phrase_timing.reconcile(parts, left, right, fix, trace if trace is not None else [],
                                        bounded=bounded)
    return [project(u, group) for u, group in zip(units, parts, strict=True)]


@dataclass
class Run:
    row: int
    first: int
    units: list
    audio: np.ndarray
    duration: int
    parts: list | None = None
    problem: tuple | None = None
    window: tuple | None = None
    check: dict | None = None
    timing: list | None = None
    retry_window: tuple | None = None
    wide_window: tuple | None = None
    skipped_retry: bool = False
    joint: bool = False

    @property
    def lang(self):
        return self.units[0]["lang"]

    def search(self, pad):
        if pad is None:
            return 0, self.duration
        # Old hints can be out of order, especially in grade C.
        return (max(0, min(u["start_ms"] for u in self.units) - pad),
                min(self.duration, max(u["end_ms"] for u in self.units) + pad))

    def request(self, pad, *, window=None):
        a, b = self.window = window if window is not None else self.search(pad)
        # Keep literal separators so a word cannot accidentally span two old units.
        text = " ".join(map(reading, self.units))
        return self.audio[a*16:b*16], text, self.lang

    def accept(self, raw, fix=None, *, bounded=False):
        self.parts = self.check = self.problem = None
        self.timing = []
        if isinstance(raw, ExhaustedOOM):
            self.problem = ("oom", str(raw))
            return
        a, b = self.window
        try:
            parts = project_run(self.units, raw, a, b, fix=fix if self.lang in QWEN else None,
                                trace=self.timing, bounded=bounded)
        except ValueError as exc:
            self.problem = ("alignment_failed", str(exc))
            return
        self.parts = parts
        start, end = self.bounds()
        if self.joint:
            lo, hi = self.search(1600)
            if start < lo or end > hi:
                self.problem = ("switch_error", "joint prediction outside the local search range")
        elif (a and start-a < 30) or (b != self.duration and b-end < 30):
            self.problem = ("switch_error", "prediction touches the edge of the search window")

    def bounds(self):
        return self.parts[0][0]["start_ms"], self.parts[-1][-1]["end_ms"]

    def audit(self):
        result = dict(first_unit=self.first + 1, unit_count=len(self.units), lang=self.lang,
                      speaker=self.units[0]["speaker"], window_ms=self.window,
                      backend="qwen" if self.lang in QWEN else "ctc")
        if self.parts:
            result["aligned_ms"] = self.bounds()
        if self.check:
            result["local_asr"] = self.check
        if self.timing:
            result["timing"] = self.timing
        if self.wide_window is not None:
            result["uncapped_window_ms"] = self.wide_window
        if self.skipped_retry:
            result["unchanged_window"] = True
        if self.joint:
            result["joint"] = True
        if self.problem:
            result["reason"], result["detail"] = self.problem
        return result


def ranges(units):
    """Split on actual ownership, not a fixed number of seconds or a stale parent timestamp."""
    for _, group in groupby(enumerate(units), key=lambda p: (p[1]["lang"], p[1]["speaker"],
                                                           p[1].get("block"))):
        items = []
        for i, unit in group:
            if (items and unit["end_ms"] - items[0]["start_ms"] > 30000
                    and ("block" not in unit or unit["start_ms"] >= items[-1]["end_ms"])):
                yield i-len(items), items
                items = []
            items.append(unit)
        yield i + 1 - len(items), items


def _verify_neighbors(runs):
    for prev, cur in zip(runs, runs[1:]):
        if prev.parts and cur.parts and prev.bounds()[1] > cur.bounds()[0]:
            why = ("switch_error", f"overlap {prev.bounds()[1]} > {cur.bounds()[0]} ms")
            prev.problem = prev.problem or why
            cur.problem = cur.problem or why
        if prev.lang != cur.lang:
            # A long run can easily meet the similarity threshold after losing
            # its opening or closing words. Require the actual switch edges too.
            for run, side in ((prev, "end"), (cur, "start")):
                if run.problem or not run.check:
                    continue
                actual = key(run.check["text"])
                targets = (key("".join(u["text"] for u in run.units)),
                           key("".join(map(reading, run.units))))
                matches = (any(actual.startswith(t[:4]) for t in targets if t)
                           if side == "start" else any(actual.endswith(t[-4:]) for t in targets if t))
                if not matches:
                    run.problem = ("switch_edge", f"local ASR disagrees at {side} of {run.lang}")


def _bounded_retry(runs, i, pad):
    """Use neighbouring hints only to avoid importing their speech on retry.

    Keep the entire current hint. If old labels overlap or are out of
    order, keep the first search margin on that side. Never cut a word
    at an estimated seam or turn these hints into output timestamps.
    """
    run = runs[i]
    lo, hi = run.search(0)
    a, b = run.search(pad)
    if i:
        prev_end = runs[i-1].search(0)[1]
        a = max(a, prev_end if prev_end <= lo else run.window[0])
    if i+1 < len(runs):
        next_start = runs[i+1].search(0)[0]
        b = min(b, next_start if next_start >= hi else run.window[1])
    return a, b


def _joint_eligible(row, runs):
    """Never impose a single ordered clock on known overlap or CTC audio."""
    return (len(runs) > 1 and runs[0].duration <= 90000
            and not row.get("overlap") and not row.get("suspected_overlap")
            and all(r.lang in QWEN for r in runs)
            and all(a.search(0)[1] <= b.search(0)[0] for a, b in zip(runs, runs[1:])))


def _joint_predictions(models, groups, reports):
    """Encode per phrase, infer per recording, then restore the original ownership."""
    requests = [(runs[0].audio, [(reading(u), QWEN[r.lang]) for r in runs for u in r.units],
                 runs[0].duration) for runs in groups.values()]
    answers = models.align_joint(requests)
    if len(answers) != len(requests):
        raise RuntimeError("joint alignment returned the wrong number of recordings")
    for (i, runs), answer in zip(groups.items(), answers):
        if isinstance(answer, ValueError):
            reports[i]["joint_check"] = dict(error=str(answer))
        else:
            groups_by_phrase, reports[i]["joint_check"] = answer
            if len(groups_by_phrase) != sum(len(r.units) for r in runs):
                raise RuntimeError("joint alignment returned the wrong number of phrases")
        for r in runs:
            r.joint = True
            r.window = (0, r.duration)
            if isinstance(answer, ValueError):
                yield r, answer
            else:
                # A word cannot migrate to another speaker, language or phrase.
                parts = groups_by_phrase[r.first:r.first+len(r.units)]
                if any(_letters(reading(u)) != "".join(_letters(t["text"]) for t in group)
                       for u, group in zip(r.units, parts, strict=True)):
                    yield r, ValueError("joint alignment words do not cover the reference phrase")
                else:
                    yield r, [t for group in parts for t in group]


def _predict_runs(models, groups, threshold, pad, retry, *, joint=None, reports=None):
    # Keep successful runs intact while revisiting only suspect boundaries.
    queue, requests = [], []
    for i, runs in groups.items():
        if joint and i in joint:
            continue
        for r in runs:
            if retry and (not r.problem or r.problem[0] == "oom" or r.skipped_retry):
                continue
            r.joint = False
            request = r.request(pad if len(runs) > 1 else None, window=r.retry_window if retry else None)
            if not RATE // 25 <= len(request[0]) <= 90 * RATE:
                r.parts = r.check = None
                r.problem = ("abnormal_duration", "alignment window outside 40 ms to 90 s")
                continue
            queue.append(r)
            requests.append(request)
    predictions = models.align(requests) if requests else []
    if len(predictions) != len(queue):
        raise RuntimeError("forced alignment returned the wrong number of runs")
    if joint:
        for run, prediction in _joint_predictions(models, joint, reports):
            queue.append(run)
            predictions.append(prediction)
    verify, clips = [], []
    for run, raw in zip(queue, predictions):
        run.accept(raw, getattr(models, "timestamp_fix", None), bounded=getattr(models, "bounded", False))
        if len(groups[run.row]) > 1 and run.parts and not run.problem:
            start, end = run.bounds()
            # Independent, unprompted recognition on the proposed interval, never on the transcript.
            clip = run.audio[max(0, start-LOCAL_PAD_MS)*16:(end+LOCAL_PAD_MS)*16]
            clips.append(clip)
            verify.append(run)
    if clips:
        predictions = models.transcribe(clips)
        if len(predictions) != len(verify):
            raise RuntimeError("local ASR returned the wrong number of runs")
        for run, hyp in zip(verify, predictions):
            run.check, code = evidence(run.units, hyp, threshold, True)
            if code:
                run.problem = (code, "local ASR does not corroborate the reference")
    for runs in groups.values():
        if retry:
            # An unchanged neighbour still has its valid ASR evidence. Recheck
            # a relational error if the other side was replaced on this pass.
            for r in runs:
                if (r.skipped_retry and r.parts and r.check and r.problem
                        and r.problem[0] == "switch_error" and r.problem[1].startswith("overlap ")):
                    r.problem = None
        _verify_neighbors(runs)


def _check_switches(models, groups, out):
    """Look beyond both local ASR crops. Only suspicious gaps consume extra GPU time."""
    probes, targets = [], []
    for i, runs in groups.items():
        report = out[i]
        if len(report["languages"]) < 2 or any(r.problem for r in runs):
            continue
        checks = report["switches"] = inspect_switches(runs)
        expected = [(j, j+1) for j, (a, b) in enumerate(zip(runs, runs[1:]), 1) if a.lang != b.lang]
        if not expected or [(c["left_run"], c["right_run"]) for c in checks] != expected:
            raise RuntimeError("missing language boundary check")
        for check in checks:
            if not check["risk"]:
                continue
            windows = check.get("probe_chunks_ms") or [check["probe_ms"]]
            check["probes"] = []
            for a, b in windows:
                if not 0 <= a < b <= runs[0].duration:
                    raise ValueError("invalid switch probe interval")
                probes.append(runs[0].audio[a*16:b*16])
                targets.append((report, check, [a, b]))
    if not probes:
        return
    predictions = models.transcribe(probes)
    if len(predictions) != len(targets):
        raise RuntimeError("switch ASR returned the wrong number of results")
    for (report, check, window), hyp in zip(targets, predictions):
        probe = dict(interval_ms=window)
        if isinstance(hyp, ValueError):
            probe.update(error=str(hyp))
            report["issues"].append("oom" if isinstance(hyp, ExhaustedOOM) else "switch_probe_failed")
        else:
            language, text = hyp
            probe.update(language=language, text=text)
            # A gap transcript may be a hallucination. Preserve the evidence for
            # review, never insert it into the source or infer its timestamps.
            if key(text) or check.get("strong"):
                report["issues"].append("switch_gap")
        check["probes"].append(probe)


def prepare_rows(rows, root, precut=False, executor=None, *, native=False):
    """CPU only. Preparations can overlap inference on the preceding batch."""
    out = [dict(issues=[]) for _ in rows]
    def prepare(i):
        row = rows[i]
        if precut:
            out[i]["merged_line"] = row["merged_line"]
            if row.get("issue"):
                out[i].update(issues=[row["issue"]], detail=row["detail"])
                return None
        try:
            samples, duration = read_audio(row, root)
        except (TypeError, OSError, ValueError, RuntimeError, AttributeError) as exc:
            out[i].update(issues=["audio_error"], detail=str(exc))
            return None
        try:
            if precut:
                from bc_realign.precut import acoustic_units
                units = acoustic_units(row, duration, native=native)
            else:
                try:
                    units = records.extract(row)
                    if not units or any(u["start_ms"] < 0 or u["end_ms"] > duration + 1 for u in units):
                        raise ValueError("source hints outside recording")
                except (ValueError, OverflowError) as original:
                    # Only a verified single-language, single-speaker transcript can
                    # discard its bad hints and search the entire recording safely.
                    try:
                        units = records.extract(records.untimed_source(row, duration))
                    except ValueError:
                        raise original
                    out[i]["whole_recording_search"] = True
        except (TypeError, KeyError, ValueError, AttributeError, IndexError, OverflowError) as exc:
            out[i].update(issues=["invalid_source"], detail=str(exc))
            return None
        out[i].update(duration_ms=duration, languages=sorted({u["lang"] for u in units}))
        return samples, units

    mapper = executor.map if executor else map
    ready = {i: pair for i, pair in enumerate(mapper(prepare, range(len(rows)))) if pair is not None}
    return out, ready


def align_rows(rows, models, root, threshold=0.80, *, precut=False, prepared=None, global_mode="reference"):
    """Only a single-language recording is gated on global recognition."""
    if global_mode not in ("reference", "skip"):
        raise ValueError("unknown multilingual global ASR mode")
    out, ready = prepared if prepared is not None else prepare_rows(rows, root, precut)
    if not ready:
        return out
    groups = {}
    for i, (samples, units) in ready.items():
        report = out[i]
        multi = len(report["languages"]) > 1
        report["global_role"] = global_mode if multi else "required"
        regions = [(0, units)] if report.get("whole_recording_search") else ranges(units)
        runs = [Run(i, first, parts, samples, report["duration_ms"]) for first, parts in regions]
        if any(r.lang not in QWEN and (not ctc.supports(r.lang) or (precut and models.ctc is None))
               for r in runs):
            report.update(detail="no configured forced aligner for this language")
            report["issues"].append("unsupported_language")
            continue
        if any(b-a > 90000 or b-a < 40 for a, b in
               (r.search(640 if len(runs) > 1 else None) for r in runs)):
            report["issues"].append("abnormal_duration")
            report["detail"] = "alignment window outside 40 ms to 90 s"
            continue
        groups[i] = runs
    global_ids = [i for i in groups if out[i]["global_role"] != "skip"]
    full = models.transcribe([ready[i][0] for i in global_ids]) if global_ids else []
    if len(full) != len(global_ids):
        raise RuntimeError("global ASR returned the wrong number of recordings")
    for i, prediction in zip(global_ids, full):
        report = out[i]
        report["asr"], issue = evidence(ready[i][1], prediction, threshold, len(groups[i]) == 1)
        if issue and report["global_role"] == "reference":
            report["global_asr_issue"] = issue
        elif issue:
            report["issues"].append(issue)
            del groups[i]
    joint = {}
    if precut and getattr(models, "bounded", False):
        joint = {i: runs for i, runs in groups.items() if _joint_eligible(rows[i], runs)}
    _predict_runs(models, groups, threshold, 640, False, joint=joint, reports=out)
    retry, margin = {}, 1600
    for i, runs in groups.items():
        if len(runs) > 1 and any(r.problem for r in runs) and not any(
                r.problem and r.problem[0] == "oom" for r in runs):
            failed = []
            for pos, r in enumerate(runs):
                if not r.problem:
                    continue
                initial = r.audit()
                if getattr(models, "bounded", False) and r.lang in QWEN:
                    r.retry_window = _bounded_retry(runs, pos, margin)
                    if r.retry_window != r.search(margin):
                        r.wide_window = r.search(margin)
                    if not r.joint and r.retry_window == r.window:
                        r.skipped_retry = True
                        continue
                failed.append(initial)
            if failed:
                out[i]["first_attempt"] = failed
                retry[i] = runs
    _predict_runs(models, retry, threshold, margin, True)
    _check_switches(models, groups, out)
    for i, runs in groups.items():
        report = out[i]
        report["runs"] = [r.audit() for r in runs]
        report["issues"] = sorted(set(report["issues"]) | {r.problem[0] for r in runs if r.problem})
        if not report["issues"]:
            report["words"] = [part for r in runs for part in r.parts]
    return out
