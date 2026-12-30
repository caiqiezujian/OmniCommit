"""Build one review view. Alignment and 1 s training rules belong to Fourth itself."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from types import SimpleNamespace

import soundfile as sf

from .sources import audio_name, evidence, timed

AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff", ".opus"}
BAD_DATA = (TypeError, KeyError, IndexError, ValueError, AttributeError, RuntimeError, OSError, OverflowError)


def checked_path(root, value):
    path = (root / value).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in AUDIO:
        raise ValueError(f"不支持此音频文件 {path.name}")
    return path


@dataclass
class Track:
    key: str
    title: str
    path: str
    frames: int = 0
    rate: int = 0
    error: str = ""
    clip: dict | None = None

    @property
    def duration(self):
        return self.frames * 1000 / self.rate if self.rate else 0

    def public(self):
        return dict(key=self.key, title=self.title, path=self.path, error=self.error,
                    rate=self.rate, duration=self.duration,
                    start=self.clip["start_frame"] * 1000 / self.rate if self.clip else 0,
                    end=self.clip["end_frame"] * 1000 / self.rate if self.clip else self.duration)


def tracks(root, row, meta):
    actual = audio_name(row)
    bg = meta.get("background_audio") or (row.get("_bc_audio") or {}).get("background_audio")
    dry = meta.get("clean_audio") or actual
    pairs = [Track("source", "原音频", actual)]
    if bg and bg != dry:
        pairs = [Track("clean", "干声", dry), Track("mix", "混音", bg)]
        pairs.sort(key=lambda t: t.path != actual)
    reference = None
    for track in pairs:
        try:
            info = sf.info(str(checked_path(root, track.path)))
            track.frames, track.rate = info.frames, info.samplerate
            if not track.frames or not track.rate:
                raise ValueError("音频为空")
            if reference and abs(track.duration-reference.duration) > 1:
                raise ValueError("与主音轨时长不一致，已禁用同步试听")
            if reference is None:
                reference = track
        except BAD_DATA as exc:
            track.error = str(exc)
    synth = row.get("synthesis") or {}
    if not reference or not isinstance(synth, dict):
        return pairs
    rate, frames = reference.rate, reference.frames
    if synth.get("sample_rate") != rate or synth.get("total_frames", frames) != frames:
        return pairs
    for i, clip in enumerate(synth.get("clips") or [], 1):
        if not isinstance(clip, dict) or not clip.get("audio"):
            continue
        a, b = clip.get("start_frame"), clip.get("end_frame")
        if not (type(a) is int and type(b) is int and 0 <= a < b <= frames):
            continue
        track = Track(f"clip{i}", f"分轨 {i} {clip.get('language') or ''}".strip(),
                      clip["audio"], frames, rate, clip=clip)
        try:
            checked_path(root, track.path)
        except BAD_DATA as exc:
            track.error = str(exc)
        pairs.append(track)
    return pairs


def audio_bytes(root, track):
    """Return PCM only, never a path or the contents of an arbitrary file."""
    import numpy as np

    if track.error:
        raise ValueError(track.error)
    path = checked_path(root, track.path)
    if track.clip:
        from shorten_codeswitch_gaps import read_donor
        clip = dict(track.clip)
        piece = read_donor(clip, root, track.rate)
        mono = np.zeros(track.frames, dtype="float32")
        mono[clip["start_frame"]:clip["end_frame"]] = piece
    else:
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
        if rate != track.rate or len(audio) != track.frames:
            raise ValueError("读取中音频已经改变")
        mono = audio.mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError("音频含非有限采样值")
    out = BytesIO()
    sf.write(out, mono, track.rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


def recast(row, root):
    import recast_1s
    from fourth_asr.chunk_refs import decode_chunk_ref

    opts = SimpleNamespace(tail_policy="short-open", continuation_gap_ms=300, number_format="normalized")
    side = {}
    term = "messages" not in row and "audio" in row and ("term" in row or "术语" in row)
    if term:
        from recast_terms_1s import term_record
        from bc_realign.records import _term_source
        _term_source(row)
        opts.language = row.get("language") or row["timestamps"][0].get("language") or "zh"
        values = row if "术语" in row else dict(row, 术语=row["term"], 句子=row["text"])
        train, stats, _ = term_record(values, root, opts, sidecar=side)
    else:
        train, stats, _ = recast_1s.recast_record(row, root, opts, sidecar=side)
    meta = train["recast"]
    turns, since = [], 0
    for i, ref in enumerate(train["audios"], 1):
        span = decode_chunk_ref(ref)
        start, end = round(span["start"] * 1000, 8), round(span["end"] * 1000, 8)
        raw = train["messages"][2*i]["content"]
        action = "WAIT" if raw == recast_1s.WAIT else "DIRECT"
        events = [e["kind"] for e in meta["events"] if e["turn"] == i]
        turns.append(dict(id=i, start=start, end=end, input=span["input_seconds"] * 1000,
                          since=since, raw=raw, text=raw.removeprefix(recast_1s.DIRECT) if action == "DIRECT" else "",
                          action=action, events=events, lang=side["turn_languages"][i-1]))
        if action == "DIRECT":
            since = end
    return dict(turns=turns, stats=dict(stats), meta=meta, term=term,
                terminal=train["messages"][-1]["content"] if len(train["messages"]) > len(turns)*2+1 else None)


def timeline(row, runs=()):
    phrases = timed(row)
    for r in runs:
        offset = r.get("first_unit", 1)-1
        for p in phrases[offset:offset+r.get("unit_count", 0)]:
            p["origin"] = r.get("origin", "")
            p["mode"] = r.get("mode", "")
    return phrases


class Recording:
    def __init__(self, source, data):
        self.source, self.data = source, data
        self.triage = None
        self.row, self.old, self.meta, self.warning = evidence(source, data)
        self.tracks = tracks(source.audio_root, self.row, self.meta)
        self.primary = next((t for t in self.tracks if not t.error), self.tracks[0])
        self.phrases = timeline(self.row, self.meta.get("runs", []))
        try:
            self.before = timeline(self.old) if self.old else []
        except BAD_DATA as exc:
            # A B/C source may have needed realignment precisely because of this.
            self.warning = f"原标注无法展示。{exc}"
            self.old, self.before = None, []
        self.cache = {}

    def describe(self):
        return dict(
            **self.data, current=self.phrases, before=self.before, warning=self.warning,
            tracks=[t.public() for t in self.tracks], primary=self.primary.key,
            length=self.primary.duration or self.data["duration"],
            check=self.meta.get("check", {}), issues=self.meta.get("issues", []),
            detail=self.meta.get("detail", ""), merged_line=self.meta.get("merged_line"),
            timing=self.meta.get("timing", {}),
        )

    def preview(self, previous=False):
        if previous in self.cache:
            return self.cache[previous]
        source = self.old if previous else self.row
        if not source:
            return None
        try:
            if self.primary.error:
                raise ValueError("音频不可用，无法按实际采样点计算 1 秒标签")
            if not previous and self.triage and self.triage.get("trim"):
                from .triage_export import apply_decision
                source = apply_decision(source, self.triage, self.data["id"])
            # Use the same time base for both sets of labels. Listening to another
            # stem does not change the clock or the training reference.
            field = ({"audios": [self.primary.path]} if "audios" in source
                     else {"audio": self.primary.path})
            result = recast(dict(source, **field), self.source.audio_root)
        except BAD_DATA as exc:
            result = dict(error=str(exc), turns=[])
        self.cache[previous] = result
        return result

    def target(self, key):
        if key == "record":
            return dict(start=0, end=self.primary.duration or self.data["duration"])
        kind, sep, n = key.partition(":")
        if not sep or not n.isdigit() or kind not in ("current", "before", "turn"):
            raise ValueError("复核位置无效")
        items = {"current": self.phrases, "before": self.before}.get(kind)
        if kind == "turn":
            items = self.preview()["turns"]
        if not 1 <= int(n) <= len(items):
            raise ValueError("复核片段或轮次不存在")
        return items[int(n)-1]
