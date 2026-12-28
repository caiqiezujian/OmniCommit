"""Regression checks for the non-ASR 27B -> native timestamps -> ABC path."""
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_flow import flow, read
from test_bc_parallel import _install, _setup
from bc_realign import (acoustic, align_only, native_align, native_export, parallel, phrase_timing, precut,
                        quality, resegment as pipe, resegment_share as share, run)
from fourth_asr.timestamped_source import parse_record


def _info(**kw):
    return dict(dict(valid=True, zero_words=0, max_move_ms=0), **kw)


def _unit(block, text, language, speaker, *search):
    u = dict(block=block, text=text, language=language, speaker=speaker)
    if search:
        u["search_ms"] = list(search)
    return u


def _job(*units, **kw):
    return dict(merged_line=1, grade="C", grade_line=1, original_line=99, audio="clean.wav",
                units=units, **kw)


def _run(monkeypatch, jobs, models, duration=5000):
    wave = np.arange(duration*16, dtype=np.float32)
    monkeypatch.setattr(acoustic, "read_audio", lambda *args: (wave, duration))
    prepared = acoustic.prepare_rows(jobs, None, precut=True, native=True)
    return native_align.align_rows(jobs, models, prepared)


def test_native_never_loads_asr_or_patches_the_official_clock(monkeypatch):
    fa = MagicMock()
    official = fa.aligner_processor.fix_timestamp
    aligner = MagicMock()
    aligner.from_pretrained.return_value = fa
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ForcedAligner=aligner))
    cfg = parallel.options(["first"], native=True)
    assert cfg.asr_model is cfg.similarity is None and cfg.alignment_policy == phrase_timing.NATIVE
    assert cfg.root.name == "bc_parallel_native" and cfg.reuse_from.name == "bc_parallel"
    assert run._buffer_size(cfg, True) == 384
    assert (cfg.workers, cfg.shards, cfg.align_batch_size, cfg.audio_budget_seconds) == (32, 256, 192, 3840)
    cfg.ctc_model = None
    models = acoustic.Models(cfg, "cpu")
    assert not hasattr(models, "asr") and "ASR" not in models.metrics.label()
    assert fa.aligner_processor.fix_timestamp is official
    assert aligner.from_pretrained.call_count == 1
    with pytest.raises(SystemExit):
        parallel.options(["first", "--root", str(cfg.reuse_from)], native=True)
    with pytest.raises(SystemExit):
        parallel.options(["first", "--export", "--pilot-rows", "1"], native=True)


def test_native_restores_exact_mixed_text_across_switches_without_old_time_hints(monkeypatch):
    job = _job(dict(_unit(0, "现在有20个，", "zh", "spk1"), alignment_text="现在有二十个，"),
               _unit(1, " Yes.", "en", "spk2"), _unit(2, " 네.", "ko", "spk2"),
               _unit(3, " 잠시만요.", "ko", "spk3"))
    original = "".join(f"<{u['language']}><{u['speaker']}>{u['text']}" for u in job["units"])
    row = dict(messages=[dict(role="assistant", content=original)], audios=["clean.wav"], output="{}")

    def infer(batch):
        (samples, text, duration), = batch
        assert duration == 5000 and len(samples) == 80000
        assert text == [("现在有二十个，", "Chinese"), (" Yes.", "English"),
                        (" 네.", "Korean"), (" 잠시만요.", "Korean")]
        return [([(0, 1210), (1480, 1800), (2930, 3200), (3230, 4840)],
                 _info(zero_words=1, max_move_ms=320, end_edits=[[1, 960, 1210], [3, 3350, 3200]]))]

    ev, = _run(monkeypatch, [job], SimpleNamespace(align_joint=infer))
    assert not ev["issues"]
    assert ev["native_check"]["turn_edits"] == [[1, 960, 1210]]
    assert ev["native_check"]["long_switch_gaps"] == [[3, 1130]]
    assert len(ev["runs"]) == 4
    rebuilt = precut.rebuild(row, job, ev)
    assert rebuilt["messages"] == row["messages"]
    assert "".join(s["source_text"] for s in json.loads(rebuilt["output"])["segments"]) == original
    assert rebuilt["timestamps"][0]["spans"][0]["alignment_text"] == "现在有二十个，"
    assert [t["start_ms"] for t in rebuilt["timestamps"]] == [0, 1480, 2930, 3230]
    assert len(parse_record(rebuilt, 5000, release_on="timed-span")) == 4
    stats = quality.Stats(1, False)
    stats.add(job, ev)
    assert stats.counts["passed"] == 1
    assert all(stats.timing[k] == 1 for k in ("zero_word", "changed_turn", "large_move", "long_switch_gap"))
    assert "未运行 ASR" in quality.markdown(stats, "pilot", True)


@pytest.mark.parametrize("lang,phrase", [("ar", "مرحبا"), ("th", "สวัสดี")])
def test_mixed_mms_and_qwen_offsets_use_recording_clock(monkeypatch, lang, phrase):
    job = _job(_unit(0, phrase, lang, "spk1", 0, 1200),
               _unit(1, " Hello.", "en", "spk2", 1600, 4900))

    def qwen(batch):
        (wave, text, length), = batch
        assert wave[0] == 1400*16 and length == 3600
        return [([(400, 2900)], _info(end_edits=[[1, 2500, 2900]]))]

    def mms(batch):
        (wave, text, code), = batch
        assert len(wave) == 1400*16 and text == phrase and code == lang
        return [[dict(text=text, start_ms=100, end_ms=1100)]]

    ev, = _run(monkeypatch, [job], SimpleNamespace(align_joint=qwen, align=mms, ctc=True))
    assert not ev["issues"]
    assert ev["native_check"]["turn_edits"] == [[2, 3900, 4300]]
    times = precut.timestamps(job, ev, annotated=True)
    assert [(u["backend"], u["start_ms"], u["end_ms"]) for u in times] == [
        ("ctc", 100, 1100), ("qwen", 1800, 4300)]
    blocked, = _run(monkeypatch, [job], SimpleNamespace(ctc=None))
    assert blocked["issues"] == ["unsupported_language"]


def test_real_overlap_is_not_forced_into_an_invented_clock_and_errors_are_isolated(monkeypatch):
    a, b = _unit(0, "啊", "zh", "spk1", 0, 1900), _unit(1, "Да", "ru", "spk2", 1550, 3100)
    jobs = [_job(a, b, overlap=True), _job(a), _job(b), _job(a), _job(issue="semantic_failed", detail="bad split"),
            _job(_unit(0, "a", "xx", "spk1")), _job(a, _unit(1, "b", "ar", "spk1"))]
    def infer(batch):
        assert len(batch) == 5
        return [([(10, 1780)], _info()), ([(10, 1100)], _info()), ([(0, 0)], _info(valid=False)),
                ValueError("model issue"), ([(0, 4000)], _info())]
    results = _run(monkeypatch, jobs, SimpleNamespace(align_joint=infer, ctc=True))
    assert [r["issues"] for r in results] == [
        ["alignment_failed"], ["alignment_failed"], ["alignment_failed"], [],
        ["semantic_failed"], ["unsupported_language"], ["invalid_source"]]
    assert "overlapping" in results[0]["detail"] and "words" not in results[0]
    assert quality.native_flags(jobs[3], results[3])["over_3s"]
    assert results[4]["source_issue"]


def test_wrong_owner_stays_pending_and_cross_file_corruption_stops_export(monkeypatch):
    job = _job(_unit(0, "你好", "zh", "spk1"), _unit(1, " Hi.", "en", "spk1"))
    ev, = _run(monkeypatch, [job], SimpleNamespace(align_joint=lambda _: [([(0, 1200), (1280, 2100)], _info())]))
    source = dict(audios=["clean.wav"], messages=[dict(role="assistant", content="<zh><spk1>你好<en><spk2> Hi.")],
                  timestamps=["old"], _bc_audio=dict(background_audio="mix.wav", original_line=99))
    raw = run.dump(source)
    job_data = run.dump(dict(job, source_sha256=run.sha(raw)))
    aligned = run.dump(dict(ev, source_sha256=run.sha(job_data)))
    entry = dict(line=16, grade="C", grade_line=1, clean_audio="clean.wav",
                 background_audio="mix.wav", original_line=99)
    record, = native_export._rebuild([(1, entry, raw, aligned, job_data)])
    assert record[4] == ["invalid_output"] and json.loads(record[6])["detail"]
    row = json.loads(record[3])
    assert row["timestamps"] == ["old"] and row["audios"] == ["mix.wav"] and "_bc_audio" not in row
    with pytest.raises(ValueError, match="不配套"):
        native_export._rebuild([(1, entry, raw, aligned, job_data+b" ")])
    with pytest.raises(ValueError, match="混音标记"):
        native_export._rebuild([(1, dict(entry, background_audio="other.wav"), raw, aligned, job_data)])


@pytest.mark.parametrize("closed", [False, True])
def test_legacy_pilot_to_native_resume_and_two_wave_export(flow, tmp_path, monkeypatch, closed):
    args, old, local, digest = _setup(flow, tmp_path, monkeypatch, closed=closed)
    parallel.main(["first", *args])
    v3 = tmp_path / "bc_parallel_v3"
    parallel.main(["first", *args, "--reuse-from", str(old), "--root", str(v3),
                   "--alignment-policy", phrase_timing.BOUNDED, "--pilot-rows", "1024"])
    before = {p: p.read_bytes() for base in (old, v3) for p in base.rglob("*") if p.is_file()}
    heard = list(flow.heard)
    args = list(args)
    index = args.index("--asr-model")
    del args[index:index+2]
    args[args.index("--workers")+1] = "2" if not closed else "1"
    args[args.index("--prefetch-workers")+1] = "2"
    calls = []

    class Native:
        def __init__(self, cfg, device):
            assert cfg.asr_model is None and device == "cpu"

        def align_joint(self, batch):
            calls.extend(len(x) // 16 for x, _, _ in batch)
            return [([(0, 1000), (1050, 1600), (1700, 4410)] if len(text) == 3 else [(100, 5890)],
                     _info(zero_words=2)) for _, text, _ in batch]

    monkeypatch.setattr(acoustic, "Models", Native)
    root = tmp_path / "bc_parallel_native"
    pilot = ["first", *args, "--pilot-rows", "1024", "--pilot-reference", str(v3)]
    summary = align_only.main(pilot)
    assert summary["after"]["counts"]["passed"] == 1
    assert summary["after"]["counts"]["not_aligned"] == int(closed)
    assert run.load(root / "pilot/plan.json")["asr"] is None
    sample, = read(root / "reports/pilot/preview.jsonl")
    assert sample["timestamps"][0]["text"] == "<zh><spk1>请把最新的"
    assert align_only.main(pilot) == summary
    assert calls == [4500]
    first = align_only.main(["first", *args, "--export"])
    assert first["timestamped_rows"] == 1 and first["pending_rows"] == int(closed)
    assert first["final"] is False
    assert calls == [4500]
    row, = read(root / "first_export/timestamped.jsonl")
    assert row["audios"] == flow.long["audios"] and "_bc_audio" not in row
    assert [s["end_ms"] for s in row["timestamps"]] == [1000, 1600, 4410]
    assert len(parse_record(row, 4500, release_on="timed-span")) == 3
    assert align_only.main(["first", *args, "--export"]) == first
    finish = ["finish", *args, "--abc", str(tmp_path / "abc")]
    if not closed:
        with pytest.raises(FileNotFoundError):
            align_only.main(finish)
        remote = tmp_path / "remaining"
        shutil.copytree(old / "snapshot/remaining", remote)
        child = pipe.manifest(remote)
        sig = _install(remote, child, local, digest)
        pipe.write_result(remote, child["parts"][0], sig, [dict(cuts=[[6]], attempts=2)])
        share.pack(remote, tmp_path / "bc_4gpu_done")
    result = align_only.main(finish)
    assert result["timestamped_rows"] == 3-int(closed) and result["pending_rows"] == int(closed)
    assert result["final"] and result["flags"]["zero_word"] == 2-int(closed)
    assert result == align_only.main(finish)
    assert calls == ([4500] if closed else [4500, 6000])
    assert flow.heard == heard
    published = read(root / "final/timestamped.jsonl")
    assert published[-2:] == [row, flow.keep]
    if closed:
        assert read(root / "final/pending.jsonl") == [flow.bad]
        reason, = read(root / "final/pending_reasons.jsonl")
        assert reason["merged_line"] == 1 and reason["issues"] == ["semantic_failed"]
    else:
        assert published[0]["audios"] == flow.bad["audios"]
        assert published[0]["timestamps"][0]["end_ms"] == 5890  # long, kept with a risk flag
        assert result["flags"]["over_3s"] == 1
    assert {p: p.read_bytes() for base in (old, v3) for p in base.rglob("*") if p.is_file()} == before
    with (root / "final/timestamped.jsonl").open("ab") as f:
        f.write(b"extra\n")
    with pytest.raises(ValueError, match="发生变化"):
        align_only.main(finish)
