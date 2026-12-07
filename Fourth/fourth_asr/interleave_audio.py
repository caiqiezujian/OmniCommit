"""Splice annotated speech at semantic boundaries and project labels onto the new WAV."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
import soundfile as sf

from .timestamped_source import Unit, parse_record
from .training_audio import SAMPLE_RATE


@dataclass
class Source:
    path: Path
    language: str
    units: tuple[Unit, ...]
    rate: int
    frames: int
    stamps: tuple[dict, ...]


def load_source(record, path, language):
    """Validate one original single-language recording using its physical duration."""
    path = Path(path).resolve()
    try:
        info = sf.info(str(path))
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"Cannot open source audio {path}: {exc}") from exc
    if info.frames < 1 or info.samplerate <= 0 or info.channels < 1:
        raise ValueError(f"Invalid source audio header: {path}")
    try:
        units = tuple(parse_record(record, info.frames * 1000 / info.samplerate))
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"Invalid source annotation in {path}: {exc}") from exc
    langs = {lang for unit in units for lang, _, text in unit.spans if text.strip()}
    if langs != {language}:
        raise ValueError(f"Source transcript must contain only {language}: {path}")
    stamps = record["timestamps"]
    if "index" in stamps[0]:
        stamps = sorted(stamps, key=lambda item: item["index"])
    for unit, stamp in zip(units, stamps):
        origins = stamp.get("merge_source_units", [])
        if not isinstance(origins, list):
            raise ValueError(f"Invalid merge_source_units in {path}")
        for origin in origins:
            if not isinstance(origin, dict):
                raise ValueError(f"Invalid merge origin in {path}")
            start_ms, end_ms = origin.get("start_ms"), origin.get("end_ms")
            if (type(start_ms) not in (int, float) or type(end_ms) not in (int, float)
                    or not unit.start_ms <= start_ms < end_ms <= unit.end_ms):
                raise ValueError(f"Invalid merge origin interval in {path}")
    return Source(path, language, units, info.samplerate, info.frames, tuple(stamps))


def _crop(source, first, last, handles, stack):
    try:
        audio = handles.get(source.path)
        if audio is None:
            audio = stack.enter_context(sf.SoundFile(str(source.path)))
            if len(audio) != source.frames or audio.samplerate != source.rate:
                raise ValueError(f"Audio changed after source validation: {source.path}")
            handles[source.path] = audio
        audio.seek(first)
        pcm = audio.read(last - first, dtype="float32", always_2d=True)
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"Cannot read source audio {source.path}: {exc}") from exc
    if len(pcm) != last - first or not np.isfinite(pcm).all():
        raise ValueError(f"Truncated or nonfinite source audio: {source.path}")
    mono = pcm[:, 0] if pcm.shape[1] == 1 else pcm.mean(axis=1, dtype=np.float32)
    if source.rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(source.rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, source.rate // divisor)
    size = round((last - first) * SAMPLE_RATE / source.rate)
    if size < 1 or size > len(mono):
        raise ValueError("Unrepresentable clip length after resampling")
    return mono[:size]


def _word_separator(previous, following, old_lang, new_lang):
    # Add layout only at splices. Preserve whitespace inside a source block.
    if not previous or not following or previous[-1].isspace() or following[0].isspace():
        return ""
    left, right = previous[-1], following[0]
    if any(lang.split("-")[0] in ("zh", "ja", "th", "yue") for lang in (old_lang, new_lang)):
        # A Chinese/Japanese turn can end in an English word. Look at the
        # written boundary so an adjacent Latin word stays separate.
        i = len(previous) - 1
        while i > 0 and unicodedata.category(left).startswith("M"):
            i -= 1
            left = previous[i]
        if all(ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN ") for ch in (left, right)):
            return " "
        return ""
    if (left.isalnum() or unicodedata.category(left).startswith("M")
            or left in '.,!?;:…")]}»”’؟،؛') and (right.isalnum() or right in '“«('):
        return " "
    return ""


def _stamp(unit, stamp, index, interval, speaker_id, leading):
    def format_parts(parts):
        tagged, bodies = [], []
        for pos, (lang, old, body) in enumerate(parts):
            text = (leading if pos == 0 else "") + body
            tagged.append(f"<{lang}><{speaker_id(old)}>{text}")
            bodies.append(text)
        return "".join(tagged), "".join(bodies)

    tagged, plain = format_parts(unit.spans)
    begin, end = interval(unit.start_ms, unit.end_ms)
    languages = list(dict.fromkeys(lang for lang, _, _ in unit.spans))
    speakers = list(dict.fromkeys(speaker_id(old) for _, old, _ in unit.spans))
    result = dict(index=index, source_text=tagged, text=tagged, text_plain=plain,
                  start_ms=begin, end_ms=end, languages=languages, speakers=speakers)
    if len(languages) == 1:
        result["language"] = languages[0]
    if len(speakers) == 1:
        result["speaker"] = speakers[0]
    if "backend" in stamp:
        result["backend"] = stamp["backend"]
    # A mixed-speaker unit without child times must stay intact at its own end.
    children = unit.children or ((unit,) if len(unit.spans) == 1 else ())
    if children:
        result["spans"] = []
        original_children = stamp.get("spans") or []
        for i, child in enumerate(children):
            lang, old, body = child.spans[0]
            text = (leading if i == 0 else "") + body
            speaker = speaker_id(old)
            start, stop = interval(child.start_ms, child.end_ms)
            item = dict(start_ms=start, end_ms=stop, language=lang, speaker=speaker,
                        text=f"<{lang}><{speaker}>{text}", text_plain=text)
            if i < len(original_children) and "alignment_text" in original_children[i]:
                item["alignment_text"] = original_children[i]["alignment_text"]
            result["spans"].append(item)
    if "merge_source_units" in stamp:
        result["merge_source_units"] = []
        for origin in stamp["merge_source_units"]:
            start, stop = interval(origin["start_ms"], origin["end_ms"])
            result["merge_source_units"].append(dict(origin, start_ms=start, end_ms=stop))
    return result


def render_sample(sources, plan, gaps_ms, destination):
    """Emit a new WAV and its timestamped record. plan uses zero-based half-open unit indices."""
    if not plan or len(gaps_ms) != len(plan) or gaps_ms[0] != 0:
        raise ValueError("Expected one gap per clip, beginning with zero")
    destination = Path(destination).absolute()
    chunks, clips, times = [], [], []
    speakers, previous_stop = {}, {}
    position = 0
    last_text = last_language = ""
    with ExitStack() as stack:
        handles = {}
        for (source_index, begin, stop), gap in zip(plan, gaps_ms):
            if not (0 <= source_index < len(sources) and type(gap) is int and gap >= 0):
                raise ValueError("Invalid source index or gap duration")
            source = sources[source_index]
            units = source.units
            if not (previous_stop.get(source.path, 0) <= begin < stop <= len(units)):
                raise ValueError("Source clips must advance in transcript order without repeated units")
            previous_stop[source.path] = stop
            selected = units[begin:stop]
            onset = selected[0].start_ms
            finish = max(u.end_ms for u in selected)
            if (any(u.end_ms > onset for u in units[:begin])
                    or (stop < len(units) and units[stop].start_ms < finish)):
                raise ValueError("Cannot splice through overlapping speech")
            first = round(onset * source.rate / 1000)
            last = round(finish * source.rate / 1000)
            if not 0 <= first < last <= source.frames:
                raise ValueError("Timestamp crop falls outside the source sample grid")
            pcm = _crop(source, first, last, handles, stack)
            gap_samples = gap * SAMPLE_RATE // 1000
            if gap_samples:
                chunks.append(np.zeros(gap_samples, dtype=np.float32))
            position += gap_samples

            def interval(start_ms, end_ms):
                left = round((round(start_ms * source.rate / 1000) - first) * SAMPLE_RATE / source.rate)
                right = round((round(end_ms * source.rate / 1000) - first) * SAMPLE_RATE / source.rate)
                if not 0 <= left < right <= len(pcm):
                    raise ValueError("Annotation outside its clip or shorter than a resampled frame")
                return (position + left) * 1000 / SAMPLE_RATE, (position + right) * 1000 / SAMPLE_RATE

            def speaker_id(old):
                return speakers.setdefault((source.path, old), f"spk{len(speakers) + 1}")

            for i in range(begin, stop):
                unit = units[i]
                space = _word_separator(last_text, unit.text, last_language, source.language) if i == begin else ""
                times.append(_stamp(unit, source.stamps[i], len(times) + 1, interval, speaker_id, space))
                last_text, last_language = unit.text, source.language
            clips.append(dict(audio=str(source.path), language=source.language,
                              source_first_unit=begin, source_stop_unit=stop, source_rate=source.rate,
                              source_start_frame=first, source_end_frame=last, source_frames=source.frames,
                              start_frame=position, end_frame=position + len(pcm), gap_before_ms=gap))
            chunks.append(pcm)
            position += len(pcm)
    sections = [{"source_text": stamp["source_text"]} for stamp in times]
    row = dict(audios=[str(destination)], timestamps=times,
               output=json.dumps({"error": None, "segments": sections}, ensure_ascii=False, separators=(",", ":")),
               messages=[{"role": "system", "content": "Transcribe the audio with language and speaker labels."},
                         {"role": "user", "content": "<audio>**Entity Reference:** []"},
                         {"role": "assistant", "content": "".join(t["source_text"] for t in times)}],
               synthesis={"sample_rate": SAMPLE_RATE, "clips": clips})
    parse_record(row, position * 1000 / SAMPLE_RATE)
    # Validate first, then publish one ordinary WAV. The run directory belongs to
    # the caller; never overwrite an original recording or a previous output.
    with destination.open("xb") as out:
        try:
            sf.write(out, np.concatenate(chunks), SAMPLE_RATE, subtype="PCM_16", format="WAV")
        except BaseException:
            out.close()
            destination.unlink(missing_ok=True)
            raise
    return row
