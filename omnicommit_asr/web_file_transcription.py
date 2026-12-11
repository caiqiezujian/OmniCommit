"""Decode file playback and map results to the original recording timeline."""
import numpy as np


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
        result = session.step(end_of_audio=True)
    else:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if trace is not None:
            trace["peak_abs"] = max(trace.get("peak_abs", 0.), float(np.max(np.abs(pcm))))
        result = session.step(pcm, final_chunk=cursor.finished)
    annotate_file_result(result, cursor, source_start, source_end)
    return result
