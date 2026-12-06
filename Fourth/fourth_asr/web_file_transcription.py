"""Run a local file through Fourth's Web playback and ASR session in process."""
from contextlib import ExitStack, closing
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from .runtime.media import MediaCursor, MediaStore
from .web_meeting import WebMeeting


def annotate_file_result(row, cursor, source_start, source_end):
    row["source_start_seconds"] = source_start
    row["source_end_seconds"] = source_end
    gap = row.get("truncation", {})
    if gap.get("status") != "gap":
        return
    for key in ("start_seconds", "end_seconds"):
        value = gap[key]
        if value == row["end_seconds"]:
            absolute = source_end
        elif value == row["start_seconds"]:
            absolute = source_start
        else:
            # Earlier completed turns lie on the chunk grid. MediaCursor rounds
            # each nominal millisecond boundary up to a whole source frame.
            rate = cursor.upload.sample_rate
            frame_offset = (round(value * 1000) * rate + 999) // 1000
            absolute = (cursor.start_frame + frame_offset) / rate
        gap["source_" + key] = absolute


def decode_file_turn(session, cursor, raw, source_start, source_end, *, trace=None):
    """Decode a released file packet or EOF and retain exact source-frame times."""
    if raw is None:
        result = session.web_step(end_of_audio=True)
    else:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if trace is not None:
            trace["peak_abs"] = max(trace.get("peak_abs", 0.), float(np.max(np.abs(pcm))))
        result = session.web_step(pcm, final_chunk=cursor.finished)
    annotate_file_result(result, cursor, source_start, source_end)
    return result


def iter_web_file_turns(path, backend, options, *, silence_detector=None, activity=None,
                        ffmpeg="ffmpeg", trace=None, engineering_options=None):
    """Yield the Web result for each audio packet and the final end-of-audio event.

    The caller supplies fresh per-file detector state. Releasing the full file
    up front removes playback delays while MediaCursor still reads one packet
    at a time and resamples only that packet's source frames. If supplied, the
    trace records the decoded file header and the stage and turn being attempted.
    """
    with ExitStack() as resources:
        store = resources.enter_context(closing(MediaStore()))
        upload = store.reserve()
        source = Path(path)
        if trace is not None:
            trace.update(stage="decode_media", wav_path=str(source))
            if source.suffix.lower() == ".wav":
                try:
                    original = sf.info(str(source))
                except (OSError, RuntimeError):
                    pass  # FFmpeg can decode WAV variants unsupported by libsndfile.
                else:
                    trace.update(source_sample_rate=original.samplerate, source_channels=original.channels)
        upload.decode(ffmpeg=ffmpeg, local_source=source)
        duration = upload.samples / upload.sample_rate
        if trace is not None:
            trace.update(duration_seconds=duration, sample_rate=upload.sample_rate, channels=1)
        cursor = MediaCursor(store.claim(upload.media_id))
        if trace is not None:
            trace["stage"] = "start_session"
        meeting = resources.enter_context(closing(WebMeeting(
            backend, options, silence_detector=silence_detector, **(engineering_options or {}))))
        while True:
            session = meeting.session
            source_start = cursor.position / upload.sample_rate
            end_of_audio = cursor.finished
            if trace is not None:
                trace.update(stage="read_wav", event="end_of_audio" if end_of_audio else "audio",
                             turn=session.turn_count + 1, start_seconds=session.heard_seconds,
                             source_start_seconds=source_start, source_end_seconds=source_start)
            raw = None
            if not end_of_audio:
                raw = cursor.next_chunk(cursor.end_seconds, options.chunk_seconds, final=True)
                if raw is None:
                    raise RuntimeError("No audio returned before the end of the decoded file")

            started = time.perf_counter()
            if trace is not None:
                trace.update(stage="decode", source_end_seconds=cursor.position / upload.sample_rate)
            result = decode_file_turn(meeting, cursor, raw, source_start, cursor.position / upload.sample_rate,
                                      trace=trace)
            result.update(type="result", queue_wait_seconds=0., new_segments=[],
                          service_seconds=time.perf_counter() - started, file_complete=cursor.finished)
            if trace is not None:
                trace["stream_step_seconds"] = trace.get("stream_step_seconds", 0.) + result["service_seconds"]
            yield result
            if end_of_audio:
                return
