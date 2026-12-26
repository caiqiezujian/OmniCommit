"""Independent ASR evidence and language-specific alignment on the original sample clock."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path
import re
import unicodedata

import numpy as np

from . import records, ctc

RATE = 16000
QWEN = dict(zh="Chinese", yue="Cantonese", en="English", fr="French", de="German",
            it="Italian", ja="Japanese", ko="Korean", pt="Portuguese", ru="Russian", es="Spanish")
NAMES = {**QWEN, **dict(ar="Arabic", th="Thai", vi="Vietnamese", id="Indonesian", tr="Turkish",
                          hi="Hindi", ms="Malay", nl="Dutch", sv="Swedish", da="Danish", fi="Finnish",
                          pl="Polish", cs="Czech", fil="Filipino", fa="Persian", el="Greek",
                          hu="Hungarian", mk="Macedonian", ro="Romanian")}


def read_audio(row, root):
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
    x = data.mean(axis=1)
    if sr != RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g)
    if not np.any(x):
        raise ValueError("zero signal")
    return x, round(frames * 1000 / sr)


def _raw_times(data):
    # qwen-asr 0.0.6 otherwise repairs non-monotone predictions by interpolation.
    # Keep raw predictions so each bad item can be isolated after a batched call.
    return data.tolist()


def _milliseconds(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not np.isfinite(seconds):
        raise ValueError("invalid model timestamp")
    return round(seconds * 1000)


def _batched(items, fn, size):
    """Isolate malformed inputs, but surface installation, memory and engine errors."""
    def call(part):
        try:
            out = fn(part)
            if len(out) != len(part):
                raise RuntimeError("model returned the wrong number of results")
            return out
        except (IndexError, ValueError, OverflowError) as exc:
            if len(part) == 1:
                return [ValueError(str(exc))]
            mid = len(part) // 2
            return call(part[:mid]) + call(part[mid:])

    return [x for i in range(0, len(items), size) for x in call(items[i:i + size])]


class Models:
    def __init__(self, args, device):
        import torch
        from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
        if device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("当前进程无法使用 CUDA，请检查 --gpus 和 PyTorch")
        if device != "cpu":
            torch.cuda.set_device(0)
        dtype = torch.float32 if device == "cpu" else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        self.batch_size = args.batch_size
        options = dict(dtype=dtype, device_map=device, local_files_only=True)
        self.asr = Qwen3ASRModel.from_pretrained(str(args.asr_model), **options,
                    max_inference_batch_size=self.batch_size, max_new_tokens=2048)
        self.fa = Qwen3ForcedAligner.from_pretrained(str(args.align_model), **options)
        self.fa.aligner_processor.fix_timestamp = _raw_times
        self.ctc = ctc.CTCAligner(str(args.ctc_model), device) if args.ctc_model else None

    def transcribe(self, wavs):
        def infer(part):
            rows = self.asr.transcribe(audio=[(x, RATE) for x in part], language=None)
            return [(r.language or "", r.text or "") for r in rows]
        return _batched(wavs, infer, self.batch_size)

    def align(self, batch):
        def infer(part):
            rows = self.fa.align(audio=[(x, RATE) for x, _, _ in part],
                                 text=[txt for _, txt, _ in part],
                                 language=[QWEN[lang] for _, _, lang in part])
            return [[dict(text=w.text, start_ms=_milliseconds(w.start_time),
                          end_ms=_milliseconds(w.end_time)) for w in row.items] for row in rows]
        qids = [i for i, (_, _, lang) in enumerate(batch) if lang in QWEN]
        out = [None] * len(batch)
        for i, value in zip(qids, _batched([batch[i] for i in qids], infer, self.batch_size)):
            out[i] = value
        for i in sorted(set(range(len(batch))) - set(qids), key=lambda i: batch[i][2]):
            x, text, lang = batch[i]
            if not self.ctc or not ctc.supports(lang):
                out[i] = ValueError(f"no local CTC aligner configured for {lang}")
                continue
            try:
                out[i] = self.ctc.align(x, text, lang)
            except (ValueError, OSError, KeyError) as exc:
                out[i] = ValueError(f"{lang} CTC: {exc}")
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


def project_run(units, tokens, left, right):
    if isinstance(tokens, ValueError):
        raise tokens
    seq, previous = [], left
    for t in tokens:
        if (not isinstance(t, dict) or not isinstance(t.get("text"), str)
                or type(t.get("start_ms")) is not int or type(t.get("end_ms")) is not int):
            raise ValueError("invalid word or time type")
        a, b = left + t["start_ms"], left + t["end_ms"]
        if not previous <= a < b <= right:
            raise ValueError(f"non-monotone, zero-length or out-of-range prediction {a}..{b} ms")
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
        parts.append(project(u, seq[first:cursor]))
    if cursor != len(seq):
        raise ValueError("unexpected trailing alignment tokens")
    return parts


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

    @property
    def lang(self):
        return self.units[0]["lang"]

    def request(self, pad):
        if pad is None:
            a, b = 0, self.duration
        else:
            a = max(0, self.units[0]["start_ms"] - pad)
            b = min(self.duration, self.units[-1]["end_ms"] + pad)
        self.window = (a, b)
        # Keep literal separators so a word cannot accidentally span two old units.
        text = " ".join(map(reading, self.units))
        return self.audio[a*16:b*16], text, self.lang

    def accept(self, raw):
        self.parts = self.check = self.problem = None
        a, b = self.window
        try:
            parts = project_run(self.units, raw, a, b)
        except ValueError as exc:
            self.problem = ("alignment_failed", str(exc))
            return
        self.parts = parts
        start, end = self.bounds()
        if (a and start-a < 30) or (b != self.duration and b-end < 30):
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


def _predict_runs(models, groups, threshold, pad, retry):
    # Keep successful runs intact while widening only suspect boundaries.
    queue, requests = [], []
    for runs in groups.values():
        for r in runs:
            if retry and not r.problem:
                continue
            queue.append(r)
            requests.append(r.request(pad if len(runs) > 1 else None))
    if not queue:
        return
    predictions = models.align(requests)
    if len(predictions) != len(queue):
        raise RuntimeError("forced alignment returned the wrong number of runs")
    verify, clips = [], []
    for run, raw in zip(queue, predictions):
        run.accept(raw)
        if len(groups[run.row]) > 1 and run.parts and not run.problem:
            start, end = run.bounds()
            # Independent, unprompted recognition on the proposed interval, never on the transcript.
            clips.append(run.audio[max(0, start-80)*16:(end+80)*16])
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
        _verify_neighbors(runs)


def align_rows(rows, models, root, threshold=0.80, *, precut=False):
    """One result per input row, including failures. No model hypothesis replaces a label."""
    out = [dict(issues=[]) for _ in rows]
    ready = {}
    for i, row in enumerate(rows):
        if precut:
            out[i]["merged_line"] = row["merged_line"]
            if row.get("issue"):
                out[i].update(issues=[row["issue"]], detail=row["detail"])
                continue
        try:
            samples, duration = read_audio(row, root)
        except (TypeError, OSError, ValueError, RuntimeError, AttributeError) as exc:
            out[i].update(issues=["audio_error"], detail=str(exc))
            continue
        try:
            if precut:
                from bc_realign.precut import acoustic_units
                units = acoustic_units(row, duration)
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
            continue
        out[i].update(duration_ms=duration, languages=sorted({u["lang"] for u in units}))
        ready[i] = (samples, units)
    if not ready:
        return out
    full = models.transcribe([samples for samples, _ in ready.values()])
    if len(full) != len(ready):
        raise RuntimeError("global ASR returned the wrong number of recordings")
    groups = {}
    for (i, (samples, units)), hyp in zip(ready.items(), full):
        report = out[i]
        regions = [(0, units)] if report.get("whole_recording_search") else ranges(units)
        runs = [Run(i, first, parts, samples, report["duration_ms"]) for first, parts in regions]
        report["asr"], issue = evidence(units, hyp, threshold, len(runs) == 1)
        if issue:
            report["issues"].append(issue)
            if len(runs) == 1:
                continue
        if any(r.lang not in QWEN and (not ctc.supports(r.lang) or (precut and models.ctc is None))
               for r in runs):
            report.update(detail="no configured forced aligner for this language")
            report["issues"].append("unsupported_language")
            continue
        if any(r.units[-1]["end_ms"] - r.units[0]["start_ms"] > 90000 for r in runs):
            report["issues"].append("abnormal_duration")
            report["detail"] = "single unit exceeds 90 s alignment budget"
            continue
        groups[i] = runs
    _predict_runs(models, groups, threshold, 640, False)
    retry = {}
    for i, runs in groups.items():
        if len(runs) > 1 and any(r.problem for r in runs):
            out[i]["first_attempt"] = [r.audit() for r in runs if r.problem]
            retry[i] = runs
    _predict_runs(models, retry, threshold, 1600, True)
    for i, runs in groups.items():
        report = out[i]
        report["runs"] = [r.audit() for r in runs]
        report["issues"] = sorted(set(report["issues"]) | {r.problem[0] for r in runs if r.problem})
        if not report["issues"]:
            report["words"] = [part for r in runs for part in r.parts]
    return out
