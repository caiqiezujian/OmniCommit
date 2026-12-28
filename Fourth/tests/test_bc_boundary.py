"""Synthetic audio on the real switch clock. No recognizer or GPU needed."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign.acoustic import Run
from bc_realign.boundary import LOCAL_PAD_MS, inspect_switches


def pair(gap=800, *, left_shrink=0, right_shrink=0):
    duration = 2000 + gap
    audio = np.zeros(duration*16, dtype=np.float32)
    runs = []
    for lang, start, end, before, after in (
            ("zh", 0, 1000, 0, 1000+left_shrink),
            ("ko", 1000+gap, duration, 1000+gap-right_shrink, duration)):
        units = [dict(lang=lang, speaker="spk1", start_ms=before, end_ms=after)]
        words = [[dict(start_ms=start, end_ms=end)]]
        runs.append(Run(0, len(runs), units, audio, duration, parts=words))
    return runs


def burst(runs, start, end, amplitude=0.1):
    segment = runs[0].audio[start*16:end*16]
    t = np.arange(len(segment)) / 16000
    segment += amplitude * np.sin(2*np.pi*t*200)


def test_only_adjacent_successful_language_switches_and_real_indices():
    left, right = pair()
    first = Run(0, 0, [dict(lang="zh", speaker="spk2")], left.audio, left.duration,
                parts=[[dict(start_ms=0, end_ms=250)]])
    left.parts[0][0]["start_ms"] = 250
    hit, = inspect_switches([first, left, right])
    assert (hit["left_run"], hit["right_run"]) == (2, 3)
    assert inspect_switches([first, left]) == []
    assert inspect_switches([first]) == []
    left.problem = ("alignment_failed", "missing")
    assert inspect_switches([first, left, right]) == []
    assert not inspect_switches(pair(gap=-1))


@pytest.mark.parametrize("gap", [0, 50, 159, 160, 161, 640, 5000, 25000])
def test_gap_length_alone_never_triggers_check(gap):
    runs = pair(gap, left_shrink=500, right_shrink=500)
    if gap <= 2*LOCAL_PAD_MS:
        burst(runs, 1000, 1000+gap)
    hit, = inspect_switches(runs)
    assert hit["gap_ms"] == gap and hit["uncovered_ms"] == max(0, gap-160)
    assert not hit["risk"] and not hit["strong"] and not hit["probe_chunks_ms"]
    assert not hit["reasons"]


@pytest.mark.parametrize("bed", ["offset", "ramp", "flat", "steady_noise", "click", "already_covered"])
def test_no_extra_calls_for_stationary_beds_or_transients(bed):
    runs = pair(left_shrink=300, right_shrink=300)
    audio = runs[0].audio
    if bed == "offset":
        audio[:] = 0.1
    elif bed == "ramp":
        audio[:] = np.arange(len(audio), dtype=np.float32)
    elif bed == "flat":
        burst(runs, 0, 2800)
    elif bed == "steady_noise":
        audio[:] = np.random.default_rng(7).standard_normal(len(audio)) * 0.015
    elif bed == "click":
        audio[1270*16] = 0.95
    elif bed == "already_covered":
        burst(runs, 1000, 1080)
        burst(runs, 1720, 1800)
    hit, = inspect_switches(runs)
    assert not hit["risk"] and hit["reasons"] == []


@pytest.mark.parametrize("side", ["left", "right"])
def test_shrinking_a_label_with_activity_in_discarded_audio(side):
    runs = pair(left_shrink=320, right_shrink=300)
    burst(runs, 0, 1000, 0.3)
    burst(runs, 1800, 2800, 0.1)
    burst(runs, 1100 if side == "left" else 1510, 1290 if side == "left" else 1690)
    original = runs[0].audio.copy()
    hit, = inspect_switches(runs)
    assert hit["risk"] and hit["strong"]
    assert hit["left_shrink_ms"] == 320 and hit["right_shrink_ms"] == 300
    assert hit["reasons"] == [side+"_shrink", "uncovered_activity"]
    assert hit["probe_ms"] == [1000, 1800]
    assert hit["probe_chunks_ms"] == [[1000, 1800]]
    assert 120 <= hit["active_ms"] <= 210
    json.dumps(hit, allow_nan=False)
    np.testing.assert_array_equal(runs[0].audio, original)


def test_quieter_second_speaker_and_short_syllable_request_a_probe():
    runs = pair(gap=300)
    burst(runs, 0, 1000, 0.5)
    burst(runs, 1300, 2300, 0.05)
    burst(runs, 1100, 1180, 0.015)
    hit, = inspect_switches(runs)
    assert hit["risk"] and not hit["strong"]
    assert hit["probe_chunks_ms"] == [[1000, 1300]]


def test_interruption_fills_whole_gap_and_lifts_the_local_floor():
    runs = pair(gap=340)
    burst(runs, 0, 1000, 0.03)
    burst(runs, 1000, 1340, 0.2)
    burst(runs, 1340, 2340, 0.06)
    hit, = inspect_switches(runs)
    assert hit["risk"] and not hit["strong"]


def test_single_impulse_does_not_promote_a_sustained_weak_bed_to_strong():
    runs = pair()
    burst(runs, 0, 1000, 0.1)
    burst(runs, 1150, 1600, 0.01)
    burst(runs, 1800, 2800, 0.1)
    runs[0].audio[1240*16] = 1.
    hit, = inspect_switches(runs)
    assert hit["risk"] and not hit["strong"]


@pytest.mark.parametrize("gap", [9999, 10000, 10001, 20000, 67003])
def test_probe_chunks_cover_long_gap_without_clipping_or_tiny_tails(gap):
    runs = pair(gap)
    burst(runs, 1000+gap-700, 1000+gap-200)
    hit, = inspect_switches(runs)
    windows = hit["probe_chunks_ms"]
    assert hit["risk"] and hit["strong"]
    assert windows[0][0] == 1000 and windows[-1][-1] == gap + 1000
    assert all(5000 <= b-a <= 10000 for a, b in windows)
    assert all(x[1]-y[0] == 320 for x, y in zip(windows, windows[1:]))
