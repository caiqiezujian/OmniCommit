"""Non-GPU controls for language-local forced alignment, safe fallback and B/C handoff."""
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_flow import flow, read
from test_bc_parallel import _install, _setup
from test_bc_native import _info, _job, _unit
from bc_realign import (acoustic, align_switch, parallel, phrase_timing, precut, quality,
                        resegment as pipe, resegment_share as share, run, switch_align as sw,
                        switch_report, switch_source, switch_windows)
from fourth_asr.timestamped_source import parse_record


def _row(*units, **extra):
    texts = [f"<{u['language']}><{u['speaker']}>{u['text']}" for u in units]
    stamps = [dict(text=t, text_plain=u["text"], start_ms=u["search_ms"][0], end_ms=u["search_ms"][1],
                   speaker=u["speaker"], language=u["language"], index=j)
              for j, (t, u) in enumerate(zip(texts, units), 1)]
    return dict(audios=["clean.wav"], messages=[dict(role="assistant", content="".join(texts))],
                output=dict(segments=[dict(source_text=t) for t in texts]), timestamps=stamps, **extra)


def _apply(monkeypatch, job, row, model, duration=5000, root=".", frames=None):
    frames = frames or 16*duration
    signal = np.arange(frames, dtype=np.float32)
    monkeypatch.setattr(acoustic, "read_audio", lambda *args, **kw: (signal, duration, frames, 16000))
    reader = SimpleNamespace(rows=lambda jobs: [row], overlap=lambda j: bool(j.get("overlap")))
    prepared = sw.prepare_rows([job], root, reader)
    ev, = sw.align_rows([job], model, prepared)
    stats = quality.Stats(1, False)
    stats.add(job, ev)
    assert stats.counts["rows"] == 1 and stats.timing["switch_rows"] == 1
    assert "分语种对齐" in quality.markdown(stats, "pilot", True)
    return ev


def _opts():
    return parallel.options(["first"], switch=True)


def test_switch_no_asr_and_independent_root(monkeypatch):
    cfg = _opts()
    assert cfg.root.name == "bc_parallel_switch" and cfg.reuse_from.name == "bc_parallel"
    assert cfg.alignment_policy == phrase_timing.SWITCH and cfg.asr_model is None
    assert cfg.align_batch_size == 192 and cfg.workers == 32 and cfg.audio_budget_seconds == 3840
    cfg.ctc_model = None
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ForcedAligner=MagicMock()))
    model = acoustic.Models(cfg, "cpu")
    assert model.native and not hasattr(model, "asr")
    with pytest.raises(SystemExit):
        parallel.options(["first", "--root", str(cfg.reuse_from)], switch=True)


def test_return_to_same_language_keeps_pauses_and_same_language_turns(monkeypatch):
    a = _unit(0, "先说，", "zh", "spk1", 0, 1000)
    b = _unit(1, "好。", "zh", "spk2", 1120, 1600)
    c = _unit(2, "네.", "ko", "spk3", 2400, 3000)
    d = _unit(3, " 继续。", "zh", "spk1", 3600, 4800)
    job, row = _job(a, b, c, d), _row(a, b, c, d)
    def infer(batch):
        assert [x[0]//16 for x, _, _ in batch] == [0, 2000, 3200]
        assert [t for _, t, _ in batch] == [[("先说，", "Chinese"), ("好。", "Chinese")],
                                           [("네.", "Korean")], [(" 继续。", "Chinese")]]
        return [([(30, 900), (1110, 1650)], _info()), ([(460, 950)], _info()),
                ([(600, 1600)], _info(end_edits=[[1, 850, 1600]]))]
    ev = _apply(monkeypatch, job, row, SimpleNamespace(align_joint=infer))
    assert ev["switch_check"]["outcome"] == "new"
    assert ev["native_check"]["turn_edits"] == []
    rebuilt = precut.rebuild(row, job, ev)
    assert [u["start_ms"] for u in rebuilt["timestamps"]] == [30, 1110, 2460, 3800]
    assert [u["speaker"] for u in rebuilt["timestamps"]] == ["spk1", "spk2", "spk3", "spk1"]
    assert rebuilt["messages"] == row["messages"]


def test_sequential_when_missing_anchor_never_moves_next_known_window(monkeypatch):
    a = _unit(0, "先说，", "zh", "spk1", 0, 1650)
    b = _unit(1, "네.", "ko", "spk2")
    c = _unit(2, " Fine.", "en", "spk3", 3550, 4800)
    job, row = _job(a, b, c), _row(a, dict(b, search_ms=[1920, 1920]), c)
    calls = []
    def infer(batch):
        calls.append([int(w[0]/16) for w, _, _ in batch])
        if len(batch) == 2:
            return [([(80, 1480)], _info()), ([(420, 1520)], _info())]
        return [([(820, 1750)], _info())]
    ev = _apply(monkeypatch, job, row, SimpleNamespace(align_joint=infer))
    assert calls == [[0, 3150], [1080]]
    assert [g[0]["start_ms"] for g in ev["words"]] == [80, 1900, 3570]
    assert ev["runs"][1]["mode"] == "sequential"


def test_invalid_old_span_can_search_by_exact_parent():
    a = _unit(0, "先说，", "zh", "spk1", 0, 1650)
    b = _unit(1, "네.", "ko", "spk2", 2020, 3350)
    row = _row(a, b)
    row["timestamps"][1]["spans"] = [dict(row["timestamps"][1], end_ms=8300)]
    parts = switch_windows.regions(_job(a, dict(b, search_ms=[2020, 8300])), row, 5000, 80000, 16000, ".")
    assert parts[1].hint == (2020, 3350) and "parent_anchor" in parts[1].notes
    assert switch_windows.window(parts, 1, 5000) == ("hint", 1620, 3750)


def test_true_overlap_prefers_exact_donor_and_keeps_regressing_end(monkeypatch, tmp_path):
    a = _unit(0, "吃饭吧。", "zh", "spk1", 0, 2950)
    b = _unit(1, " 네.", "ko", "spk2", 1510, 2050)
    clips = []
    for i, (lang, start, end) in enumerate([("zh", 0, 3200), ("ko", 1450, 2210)]):
        size = (end-start)*16
        path = tmp_path / f"speaker{i}.wav"
        data = np.zeros(size+100, dtype="float32")
        data[32:32+size] = (i+1)*.25
        sf.write(path, data, 16000)
        clips.append(dict(audio=path.name, language=lang, start_frame=start*16, end_frame=end*16,
                          source_rate=16000, source_start_frame=32, source_end_frame=32+size,
                          source_frames=len(data)))
    row = _row(a, b, synthesis=dict(sample_rate=16000, clips=clips))
    job = _job(a, b, overlap=True, suspected_overlap=True)
    def infer(batch):
        assert np.all(batch[0][0] == .25) and np.all(batch[1][0] == .5)
        return [([(0, 2870)], _info()), ([(90, 630)], _info())]
    ev = _apply(monkeypatch, job, row, SimpleNamespace(align_joint=infer), root=tmp_path)
    assert ev["switch_check"]["overlap_starts"] == [2]
    assert [r["mode"] for r in ev["runs"]] == ["donor", "donor"]
    rebuilt = precut.rebuild(row, job, ev)
    assert [(u.start_ms, u.end_ms) for u in parse_record(rebuilt, 5000)] == [(0, 2870), (1540, 2080)]
    ev["switch_check"]["overlap_starts"].clear()
    with pytest.raises(ValueError, match="时间无效"):
        precut.rebuild(row, job, ev)
    clips[0]["source_frames"] += 1
    (tmp_path / clips[1]["audio"]).unlink()
    fallback = _apply(monkeypatch, job, row, SimpleNamespace(align_joint=lambda batch: [
        ([(0, 2870)], _info()), ([(90, 630)], _info())]), root=tmp_path)
    assert all(r["mode"] == "clip" for r in fallback["runs"])
    assert quality.native_flags(job, fallback)["donor_missing"]


@pytest.mark.parametrize("damage", ["language", "rate", "end", "old"])
def test_stale_synthesis_never_trusted(monkeypatch, damage):
    a = _unit(0, "今天", "zh", "spk1", 0, 1100)
    b = _unit(1, " Hi", "en", "spk2", 2500, 4600)
    doc = dict(sample_rate=16000, clips=[dict(language="zh", start_frame=0, end_frame=24000),
                                         dict(language="en", start_frame=40000, end_frame=80000)])
    row = _row(a, b, synthesis=doc)
    if damage == "language":
        doc["clips"][1]["language"] = "ko"
    elif damage == "rate":
        doc["sample_rate"] = 48000
    elif damage == "end":
        doc["clips"][1]["end_frame"] += 1
    else:
        row["original_synthesis"] = row.pop("synthesis")
    def infer(batch):
        assert [t for _, _, t in batch] == [1500, 2900]
        return [([(0, 1100)], _info()), ([(410, 2100)], _info())]
    ev = _apply(monkeypatch, _job(a, b), row, SimpleNamespace(align_joint=infer))
    assert "unmatched_clips" in ev["switch_check"]["regions"][0]["notes"]
    assert [r["mode"] for r in ev["runs"]] == ["hint", "hint"]


@pytest.mark.parametrize("use_span", [False, True])
def test_only_bad_language_falls_back_and_its_old_clock_stays_whole(monkeypatch, use_span):
    a = _unit(0, "先说，", "zh", "spk1", 0, 1200)
    b = _unit(1, "네, 잠시만요.", "ko", "spk2", 1800.5, 3001.75)
    c = _unit(2, " Right.", "en", "spk3", 3700, 4800)
    row = _row(a, b, c)
    if use_span:
        row["timestamps"][1]["spans"] = [dict(row["timestamps"][1], start_ms=1802.25)]
    job = _job(a, dict(b, text="네,"), dict(b, text=" 잠시만요."), c)
    def infer(batch):
        outputs = {"Chinese": ([(110, 1080)], _info()), "Korean": ValueError("isolated zero"),
                   "English": ([(520, 1420)], _info())}
        return [outputs[text[0][1]] for _, text, _ in batch]
    ev = _apply(monkeypatch, job, row, SimpleNamespace(align_joint=infer))
    assert ev["switch_check"]["outcome"] == "partial"
    assert [r["origin"] for r in ev["runs"]] == ["qwen_new", "original_span" if use_span else "original_segment",
                                                  "qwen_new"]
    rebuilt = precut.rebuild(row, job, ev)
    assert len(rebuilt["timestamps"]) == 3
    assert [(p.start_ms, p.end_ms) for p in parse_record(rebuilt, 5000)] == [
        (110, 1080), (1802.25 if use_span else 1800.5, 3001.75), (3820, 4720)]
    assert ev["runs"][2]["first_unit"] == 3
    ev["resolved_units"][1]["speaker"] = "spk3"
    with pytest.raises(ValueError, match="归属"):
        precut.rebuild(row, job, ev)


@pytest.mark.parametrize("lang,word", [("ar", "مرحبا"), ("th", "สวัสดี")])
def test_mms_local_clock_and_unsupported_language_reuse(monkeypatch, lang, word):
    a = _unit(0, "你好", "zh", "spk1", 0, 1200)
    b = _unit(1, word, lang, "spk2", 2400, 4250)
    row, job = _row(a, b), _job(a, b)
    def mms(batch):
        (wave, txt, language), = batch
        assert txt == word and lang == language and wave[0] == 2000*16
        return [[dict(text=word, start_ms=310, end_ms=2260)]]
    model = SimpleNamespace(ctc=True, align=mms, align_joint=lambda q: [([(120, 1220)], _info())])
    ev = _apply(monkeypatch, job, row, model)
    assert [r["origin"] for r in ev["runs"]] == ["qwen_new", "ctc_new"]
    assert ev["words"][1][0]["start_ms"] == 2310
    model.ctc = None
    kept = _apply(monkeypatch, job, row, model)
    assert kept["switch_check"]["outcome"] == "partial"
    assert kept["words"][1][0]["start_ms"] == 2400
    assert kept["switch_check"]["regions"][1]["attempts"][0]["reason"] == "unsupported_language"


def test_unverified_overlap_is_requeried_not_clamped(monkeypatch):
    a = _unit(0, "开会", "zh", "spk1", 0, 1900)
    b = _unit(1, " 네.", "ko", "spk2", 2100, 4200)
    calls = []
    def infer(batch):
        calls.append([(int(w[0]/16), d) for w, _, d in batch])
        if len(calls) == 1:
            return [([(100, 2200)], _info()), ([(80, 2450)], _info())]
        return [([(60, 1760)], _info()), ([(100, 2110)], _info())]
    ev = _apply(monkeypatch, _job(a, b, overlap=True), _row(a, b), SimpleNamespace(align_joint=infer))
    assert calls == [[(0, 2300), (1700, 2900)], [(0, 2000), (2000, 2600)]]
    assert ev["switch_check"]["overlap_starts"] == []
    assert [r["mode"] for r in ev["runs"]] == ["bounded", "bounded"]
    assert [w[0]["start_ms"] for w in ev["words"]] == [60, 2100]


def test_no_fake_time_after_semantic_failure_or_bad_old_clock(monkeypatch):
    a = _unit(0, "可以。", "zh", "spk1", 100, 2000)
    row = _row(a)
    issue = _job(issue="semantic_failed", detail="bad cuts")
    old = _apply(monkeypatch, issue, row, SimpleNamespace())
    assert old["retained_row"] and not old["issues"] and "words" not in old
    invalid = _apply(monkeypatch, _job(issue="invalid_source", detail="bad source"), row, SimpleNamespace())
    assert invalid["issues"] == ["invalid_source"]
    row["timestamps"][0]["end_ms"] = 5200
    pending = _apply(monkeypatch, issue, row, SimpleNamespace())
    assert pending["issues"] == ["semantic_failed"]
    err = SimpleNamespace(align_joint=lambda batch: [ValueError("bad timing")])
    rejected = _apply(monkeypatch, _job(a), row, err)
    assert rejected["issues"] == ["alignment_failed"] and "words" not in rejected
    row["timestamps"][0]["end_ms"] = 2000
    original = _apply(monkeypatch, _job(a), row, err)
    assert original["retained_row"] and original["switch_check"]["outcome"] == "original"


def test_no_copy_across_mixed_parent_when_one_side_failed(monkeypatch):
    a = _unit(0, "开会", "zh", "spk1", 0, 1200)
    b = _unit(1, " 네.", "ko", "spk2", 2400, 4600)
    row = _row(a, b)
    raw = row["messages"][0]["content"]
    row.update(timestamps=[dict(start_ms=0, end_ms=4600, text=raw)],
               output=dict(segments=[dict(source_text=raw)]))
    def infer(batch):
        return [([(100, 1110)], _info()) if t[0][1] == "Chinese" else ValueError("invalid") for _, t, _ in batch]
    ev = _apply(monkeypatch, _job(a, b, overlap=True), row, SimpleNamespace(align_joint=infer))
    assert ev["retained_row"] and "words" not in ev and "resolved_units" not in ev


def test_true_action_difference_on_the_same_recast_audio(tmp_path):
    a = _unit(0, "继续看看。", "zh", "spk1", 0, 3700)
    b = _unit(1, "네,", "ko", "spk2", 3960, 4560)
    c = _unit(1, " 잠시만요.", "ko", "spk2", 4700, 5580)
    row = _row(a, b, c)
    sf.write(tmp_path / "clean.wav", np.ones(96000)*.25, 16000)
    before = switch_report._actions(row, tmp_path)
    row["timestamps"][1]["start_ms"] = 4040
    after = switch_report._actions(row, tmp_path)
    assert before[0][4] is False and after[0][4] is True
    assert (before[1], after[1]) == (0, 1)


@pytest.mark.parametrize("closed", [False, True])
def test_switch_old_pilot_to_resume_and_rest_with_full_abc(flow, tmp_path, monkeypatch, closed):
    args, old, local, digest = _setup(flow, tmp_path, monkeypatch, closed=closed)
    index_path = tmp_path / "overlap_bc/index.tsv"
    saved_index = index_path.read_bytes()
    if not closed:
        index_path.unlink()  # Added after the old pilot. Its phrases must remain immutable.
    parallel.main(["first", *args])
    v3 = tmp_path / "bc_parallel_v3"
    parallel.main(["first", *args, "--reuse-from", str(old), "--root", str(v3),
                   "--alignment-policy", phrase_timing.BOUNDED, "--pilot-rows", "1024"])
    if not closed:
        index_path.write_bytes(saved_index)
    before = {p: p.read_bytes() for base in (old, v3) for p in base.rglob("*") if p.is_file()}
    index = args.index("--asr-model")
    del args[index:index+2]
    args[args.index("--workers")+1] = "2"
    args[args.index("--prefetch-workers")+1] = "2"
    calls = []
    class Model:
        def __init__(self, cfg, device):
            assert cfg.asr_model is None
        def align_joint(self, batch):
            calls.extend(len(x)//16 for x, _, _ in batch)
            return [([(0, 1000), (1050, 1600), (1700, 4410)] if len(t) == 3 else [(100, 5800)],
                     _info()) for _, t, _ in batch]
    monkeypatch.setattr(acoustic, "Models", Model)
    root = tmp_path / "bc_parallel_switch"
    pilot = ["first", *args, "--pilot-rows", "1024", "--pilot-reference", str(v3)]
    summary = align_switch.main(pilot)
    assert summary["after"]["timing"]["switch_new"] == 1
    assert summary["after"]["timing"]["switch_original"] == int(closed)
    assert summary["after"]["groups"]["overlap"]["passed"] == 1
    assert (root / "overlap_overlay").is_dir() != closed
    assert summary["recast"]["paired_rows"] == 1 + int(closed)
    assert summary["recast"]["changed_rows"] == 1
    assert read(root / "reports/pilot/action_changes.jsonl")
    assert align_switch.main(pilot) == summary
    assert calls == [4500]
    first = align_switch.main(["first", *args, "--export"])
    assert first["timestamped_rows"] == 1+int(closed) and first["pending_rows"] == 0
    assert calls == [4500]
    finish = ["finish", *args, "--abc", str(tmp_path / "abc")]
    if not closed:
        remote = tmp_path / "remaining"
        shutil.copytree(old / "snapshot/remaining", remote)
        child = pipe.manifest(remote)
        sig = _install(remote, child, local, digest)
        pipe.write_result(remote, child["parts"][0], sig, [dict(cuts=[[6]], attempts=2)])
        share.pack(remote, tmp_path / "bc_4gpu_done")
    result = align_switch.main(finish)
    assert result["timestamped_rows"] == 3 and result["pending_rows"] == 0
    assert result["bc_outcomes"]["new"] == 2-int(closed)
    assert result == align_switch.main(finish)
    assert calls == ([4500] if closed else [4500, 6000])
    rows = read(root / "final/timestamped.jsonl")
    assert rows[-1] == flow.keep and rows[1]["audios"] == flow.long["audios"]
    assert [t["end_ms"] for t in rows[1]["timestamps"]] == [1000, 1600, 4410]
    assert rows[0]["audios"] == flow.bad["audios"]
    if closed:
        assert rows[0] == flow.bad
        assert result["bc_outcomes"]["original"] == 1 and result["flags"]["original_timing"] == 1
    provenance = read(root / "final/provenance.jsonl")
    assert [item["timestamped_line"] for item in provenance] == [1, 2]
    assert [item["grade"] for item in provenance] == ["C", "B"]
    assert {p: p.read_bytes() for base in (old, v3) for p in base.rglob("*") if p.is_file()} == before
    plan = run.load(root / "first/plan.json")
    reader = switch_source.Originals(plan)
    task, = read(old / "first/phrases/B.jsonl")
    with pytest.raises(ValueError, match="不匹配"):
        list(reader.rows([dict(task, source_sha256="bogus")]))
    (root / "source_index/B").write_bytes(b"broken")
    with pytest.raises(ValueError, match="损坏"):
        switch_source.Originals(plan)


def test_physical_noninteger_clip_boundaries_and_returning_language(monkeypatch):
    a = _unit(0, "好", "zh", "spk1", 0, 900)
    b = _unit(1, " Yes", "en", "spk2", 1110, 2000)
    c = _unit(2, " 继续", "zh", "spk1", 2510, 4400)
    clips = [dict(language=lang, start_frame=start, end_frame=end) for lang, start, end in
             [("zh", 3, 16007), ("en", 16008, 35000), ("zh", 36805, 78000)]]
    row = _row(a, b, c, synthesis=dict(sample_rate=16000, clips=clips))
    def infer(batch):
        assert [(int(x[0]), int(x[-1])) for x, _, _ in batch] == [(3, 16006), (16008, 34999), (36805, 77999)]
        return [([(40, 880)], _info()) for _ in batch]
    ev = _apply(monkeypatch, _job(a, b, c), row, SimpleNamespace(align_joint=infer))
    assert [r["mode"] for r in ev["runs"]] == ["clip"]*3
    assert [u["start_ms"] for u in precut.rebuild(row, _job(a, b, c), ev)["timestamps"]] == [40, 1040, 2340]


def test_original_resample_phase_survives_shorten(tmp_path):
    signal = pytest.importorskip("scipy.signal")
    path = tmp_path / "source.wav"
    pcm = np.sin(np.arange(9600, dtype="float32") / 29) * .25
    sf.write(path, pcm, 8000, subtype="FLOAT")
    clip = dict(audio=path.name, start_frame=5, end_frame=16005, source_frames=9600, source_rate=8000,
                source_start_frame=109, source_end_frame=8109,
                resample_crop=dict(source_start_frame=100, source_end_frame=9500, offset_frames=17))
    expected = signal.resample_poly(pcm[100:9500], 2, 1)[17:16017]
    np.testing.assert_allclose(switch_windows._donor(clip, tmp_path, 16000), expected)


def test_invalid_child_can_recover_exact_parent_cut(monkeypatch):
    a = _unit(0, "开会。", "zh", "spk1", 0, 1900)
    row = _row(a)
    row["timestamps"][0]["spans"] = [dict(row["timestamps"][0], start_ms=1900)]
    job = _job(a)
    ev = _apply(monkeypatch, job, row, SimpleNamespace(align_joint=lambda batch: [ValueError("no clock")]))
    assert ev["switch_check"]["outcome"] == "recovered_cuts" and not ev["issues"]
    result = precut.rebuild(row, job, ev)
    assert result["timestamps"][0]["backend"] == "original_segment"
    assert parse_record(result, 5000, release_on="timed-span")[0].end_ms == 1900


def test_switch_progress_counts_reuse_separately():
    import multiprocessing as mp
    progress = run._Progress(mp.get_context("spawn"), 7, 2, native=True, switch=True)
    progress.record([dict(switch_check=dict(outcome=state), issues=["invalid"] if state == "pending" else [])
                     for state in ("new", "partial", "original", "recovered_cuts", "pending")])
    label = progress.label()
    assert "复用 2" in label and "全新时间 1，局部回退 1，全部用旧时间 2，待复核 1" in label
