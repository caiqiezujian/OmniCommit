"""CPU tests for the 8+4 cutover, standalone requeue, partial reports and ordered publication."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_flow import flow, read, TRANSCRIPT
from test_bc_resegment_share import hosts, OK, ALTERNATE, FINAL, PENDING
from test_bc_resegment_share_cli import FAKE_VLLM
from bc_realign import handoff, parallel, partition, quality, resegment as pipe, resegment_share as share, waves
from bc_realign.run import dump, load, sha


def _files(folder):
    return {p.name: p.read_bytes() for p in (folder / "answers").glob("*")}


def test_partial_overlap_and_standalone_bundle(hosts, tmp_path):
    eight, four, parts, child, sig, other = hosts
    remote = tmp_path / "four copies"
    back, snapshot = tmp_path / "back", tmp_path / "snapshot"
    invalid = dict(error=pipe.read_part(eight, parts[-1])[0]["error"], source_error=True, attempts=0)
    recovered = dict(pending=True, attempts=3, error="from old recovery")
    pipe.write_result(eight, parts[-2], sig, [OK, FINAL, FINAL])
    pipe.write_result(eight, parts[4], sig, [PENDING, recovered, OK])
    pipe.write_result(four, child[0], other, [invalid, OK])
    pipe.write_result(four, child[1], other, [ALTERNATE, PENDING, OK])
    (eight / "answers/000005.tmp").write_bytes(b"half written")
    share.pack(four, back)
    before = _files(eight), _files(four), _files(back)
    with pipe.exclusive(eight), pytest.raises(ValueError, match="独占"):
        handoff.split(eight, back, snapshot, workers=1)
    info = handoff.split(eight, back, snapshot, workers=2)
    assert (_files(eight), _files(four), _files(back)) == before
    assert info["counts"] == dict(ready=16, from_eight=14, from_four=2, invalid_source=1,
                                   pending=3, unstarted=9, both=3, different_valid_cuts=1, review=0)
    assert info["remaining"] == 12
    conflicts = read(snapshot / "decisions" / parts[-2]["name"])
    assert conflicts[0]["answer"] == OK and conflicts[0]["alternate"] == ALTERNATE
    assert conflicts[1]["answer"] == PENDING and conflicts[2]["answer"] == OK
    shutil.copytree(snapshot / "remaining", remote)
    sub = pipe.manifest(remote)
    todo = [x for part in sub["parts"] for x in pipe.read_part(remote, part)]
    assert [x["meta"]["merged_line"] for x in todo] == [13, 14, *range(16, 25), 26]
    assert [x["retry_seed"] for x in todo if "retry_seed" in x] == [PENDING, recovered, PENDING]
    # The remote server only needs the new bundle, weights and vLLM. No repo, audios or old job.
    fake, logs = tmp_path / "fake", tmp_path / "remote"
    fake.mkdir()
    logs.mkdir()
    (fake / "vllm.py").write_text(FAKE_VLLM, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(fake), TEST_GENERATIONS=str(logs))
    done = tmp_path / "done"

    def execute(*argv):
        proc = subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", *map(str, argv)], cwd=remote,
                              env=env, timeout=100, encoding="utf-8", capture_output=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr

    execute("run_4gpu.py", "--gpu-memory", "0.78")
    execute("run_4gpu.py")
    assert sum(len(read(p)) for p in logs.glob("*.jsonl")) == 12
    execute("runtime/bc_realign/resegment_share.py", "pack", ".", done)
    first = list(handoff.decisions(snapshot, info))
    second = list(handoff.decisions(snapshot, info, done))
    assert all((a is None) != (b is None) for a, b in zip(first, second, strict=True))
    assert [second[k - 1][2]["attempts"] for k in (13, 14, 16, 26)] == [2, 4, 1, 2]
    assert (_files(eight), _files(four), _files(back)) == before
    with pytest.raises(ValueError, match="不可按原分片"):
        share.merge(eight, done, workers=1)
    with pytest.raises(ValueError, match="不匹配"):
        list(handoff.decisions(snapshot, info, back))
    (done / "answers/000000.jsonl").unlink()
    with pytest.raises(ValueError, match="打包清单"):
        list(handoff.decisions(snapshot, info, done))


def test_broken_pack_cannot_install_or_destroy_old_answers(hosts, tmp_path):
    eight, four, parts, child, sig, other = hosts
    back, snapshot = tmp_path / "back", tmp_path / "snapshot"
    pipe.write_result(four, child[1], other, [OK, PENDING, FINAL])
    share.pack(four, back)
    old = _files(eight)
    (back / "answers/000001.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="损坏"):
        handoff.split(eight, back, snapshot, 1)
    assert _files(eight) == old and not snapshot.exists()


def _install(folder, info, local, verified=None):
    folder.mkdir(exist_ok=True)
    cfg = dict(manifest=sha(dump(info)), code=pipe.code_id(), **local, tp=2, max_model_len=8192, retries=1)
    (folder / "manifest.json").write_bytes(dump(info))
    (folder / "inference.json").write_bytes(dump(cfg))
    (folder / "answers").mkdir()
    if verified:
        (folder / "verified.json").write_bytes(dump(dict(**local, model_hash=verified)))
    return sha(dump(cfg))


def _setup(flow, tmp_path, monkeypatch, *, closed=False):
    model = tmp_path / "local_model"
    (model / "ar").mkdir()
    (model / "ar/config.json").write_bytes(b"{}")
    local, digest = share.model_identity(model)
    master, old = tmp_path / "bc_resegment_work_v3", tmp_path / "old"
    monkeypatch.setattr(pipe, "PART_SIZE", 1)
    partition.run(flow.prepared, tmp_path / "merged", workers=1)
    info = pipe.prepare(tmp_path / "merged/merged.jsonl", master, workers=1)
    sig = _install(master, info, local)
    part0, part1 = info["parts"]
    assert pipe.read_part(master, part0)[0]["meta"]["grade"] == "C"
    job = pipe.read_part(master, part1)[0]["job"]
    assert job["blocks"][0]["text"] == TRANSCRIPT
    selected = dict(part1, name="000000.jsonl", original=part1["name"])
    child = dict(version=1, jobs=1, invalid=0, rows=1, partial=True, parts=[selected],
                 share=dict(parent=sig, model_hash=digest, model_dir=str(model), code=pipe.code_id(),
                            policy=share.policy(load(master / "inference.json"))))
    four_sig = _install(old, child, local, digest)
    pipe.write_result(master, part0, sig, [FINAL if closed else PENDING])
    cuts = pipe.text.validate(job, json.dumps([["请把最新的", "会议记录", "放在桌上。"]]))
    pipe.write_result(old, selected, four_sig, [dict(cuts=cuts, attempts=1)])
    share.pack(old, tmp_path / "bc_4gpu_snapshot")
    # Older releases packed result-only snapshots without the inventory.
    (tmp_path / "bc_4gpu_snapshot/packed.json").unlink()
    args = ["--data-dir", str(tmp_path), "--workers", "1"]
    meta = parallel.main(["split", *args])
    assert meta["remaining"] == (0 if closed else 1)
    assert meta["counts"]["ready"] == 1
    overlap = tmp_path / "overlap_bc"
    overlap.mkdir()
    (overlap / "index.tsv").write_text("original_line\toutput_line\tline\tgrade\tgrade_line\treasons\n"
                                       "2\t2\t2\tB\t1\tlong\n", encoding="utf-8")
    return [*args, "--prepared", str(flow.prepared), "--gpus", "cpu", "--asr-model", str(model),
            "--align-model", str(model), "--ctc-model", str(model), "--report-every", "1",
            "--shards", "2", "--prefetch-workers", "0"], tmp_path / "bc_parallel", local, digest


@pytest.mark.parametrize("closed", [True, False])
def test_two_waves_first_before_four_done_and_restore_paths(flow, tmp_path, monkeypatch, closed):
    args, root, local, digest = _setup(flow, tmp_path, monkeypatch, closed=closed)
    finish = ["finish", *args, "--abc", str(tmp_path / "abc")]
    with pytest.raises(ValueError, match="尚未完成"):
        parallel.main(finish)
    report = parallel.main(["first", *args])
    assert report["counts"]["passed"] == 1
    assert report["groups"]["overlap"]["passed"] == 1
    assert report["counts"]["not_aligned"] == int(closed)
    assert report["durations"]["phrases"] == 3
    assert (root / "reports/first/000000001.md").exists()
    assert read(root / "reports/first/examples.jsonl")[0]["phrases"][0]["new_ms"] == [100, 1390]
    first_writes = {p: p.stat().st_mtime_ns for p in (root / "first/align").glob("*")}
    parallel.main(["first", *args])
    assert flow.heard == [4500]
    with pytest.raises(ValueError, match="发生变化"):
        parallel.main([*finish, "--similarity", "0.9"])
    if not closed:
        with pytest.raises(FileNotFoundError):
            parallel.main(finish)
        assert not (root / "rest/phrases").exists()
        remote = tmp_path / "remaining"
        shutil.copytree(root / "snapshot/remaining", remote)
        child = pipe.manifest(remote)
        sig = _install(remote, child, local, digest)
        part, = child["parts"]
        pipe.write_result(remote, part, sig, [PENDING])
        with pytest.raises(ValueError, match="待重试"):
            share.pack(remote, tmp_path / "bc_4gpu_done")
        pipe.write_result(remote, part, sig, [dict(cuts=[[6]], attempts=2)])
        share.pack(remote, tmp_path / "bc_4gpu_done")
    else:
        assert not (root / "snapshot/remaining").exists()
    result = parallel.main(finish)
    assert result["pending_rows"] == result["structural_only_rows"] == result["timestamped_rows"] == 1
    assert read(root / "screened/timestamped.jsonl")[0]["audios"] == flow.long["audios"]
    assert read(root / "screened/pending.jsonl")[0]["audios"] == flow.bad["audios"]
    assert read(root / "screened/structural_only.jsonl")[0]["audios"] == flow.keep["audios"]
    assert load(root / "reports/all/latest.json")["counts"]["rows"] == 2
    assert [r["merged_line"] for r in read(root / "realigned/word_timestamps.jsonl")] == [2, 1]
    assert parallel.main(finish) == result
    assert flow.heard == ([4500] if closed else [4500, 6000])
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in first_writes.items())


def test_partial_monotone_reports_short_switch_and_failed_rows(tmp_path):
    work, folder = tmp_path / "first", tmp_path / "reports"
    (work / "align").mkdir(parents=True)
    units = [dict(text="昨天", language="zh", search_ms=[0, 2000]),
             dict(text="네", language="ko", search_ms=[2000, 2500])]
    rows = [dict(merged_line=n, grade="B", grade_line=n, audio="foo.wav", original_line=n, units=units,
                 suspected_overlap=True) for n in (1, 2)]
    raw = list(map(dump, rows))
    (work / "B.jsonl").write_bytes(b"".join(raw))
    plan = dict(phrases=str(work), parts=[dict(grade="B", start=0, end=sum(map(len, raw)), name="B-0001")])
    index = dict(rows=2, overlap_index=False)
    watch = quality.Monitor(work, plan, index, folder, 1)
    ev1 = dump(dict(merged_line=1, issues=[], source_sha256=sha(raw[0]),
                    words=[[dict(start_ms=0, end_ms=5200)], [dict(start_ms=5300, end_ms=5500)]]))
    ev2 = dump(dict(merged_line=2, issues=["alignment_failed"], source_sha256=sha(raw[1])))
    path = work / "align/B-0001.partial"
    path.write_bytes(ev1 + ev2[:20])
    watch.poll()
    assert load(folder / "latest.json")["counts"]["rows"] == 1
    watch.poll()
    path.write_bytes(ev1 + ev2)
    watch.poll()
    path.rename(path.with_suffix(".jsonl"))
    watch.poll(final=True)
    assert watch.stats.counts["rows"] == 2
    assert watch.stats.durations == dict(phrases=2, gt_2000ms=1, gt_3000ms=1, gt_5000ms=1)
    for key in ("short_switch", "brief_switch", "multilingual", "suspected_overlap"):
        assert watch.stats.groups[key] == dict(passed=1, failed=1)
    assert "未提供索引" in (folder / "latest.md").read_text(encoding="utf-8")
    replay = quality.Monitor(work, plan, index, folder, 1)
    assert replay.run(lambda: None) == watch.stats.summary(True)
    path.with_suffix(".jsonl").write_bytes(ev1 + ev1)
    with pytest.raises(ValueError, match="错位"):
        quality.Monitor(work, plan, index, folder, 1).poll(final=True)


def test_interleaved_grade_join_rejects_gaps_and_duplicate_ownership(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "B.jsonl").write_bytes(b"1\n2\n3\n4\n")
    (prepared / "C.jsonl").write_bytes(b"")

    def phase(name, positions):
        work = tmp_path / name
        (work / "align").mkdir(parents=True)
        (work / "C.jsonl").write_bytes(b"")
        jobs = b"".join(dump(dict(grade="B", grade_line=n)) for n in positions)
        (work / "B.jsonl").write_bytes(jobs)
        (work / "align/block.jsonl").write_bytes(b"".join(dump(dict(id=n)) for n in positions))
        return work, dict(phrases=str(work), parts=[dict(name="block", grade="B", start=0, end=len(jobs))])

    first = phase("first", [1, 3])
    counts = dict(B=4, C=0)
    batches = waves.joined_batches(prepared, [first, phase("rest", [2, 4])], counts)
    assert [(pos, int(original), json.loads(ev)["id"]) for (batch,) in batches
            for _, pos, original, ev, _, _ in batch] == [(n, n, n) for n in range(1, 5)]
    for name, positions in (("missing", [2]), ("duplicate", [1, 2, 4])):
        with pytest.raises(ValueError, match="重复|合计行数"):
            list(waves.joined_batches(prepared, [first, phase(name, positions)], counts))


def test_tampered_returned_cuts_and_wrong_overlap_never_reach_model(flow, tmp_path, monkeypatch):
    args, root, local, digest = _setup(flow, tmp_path, monkeypatch)
    bad = tmp_path / "bad.tsv"
    bad.write_text("original_line\tline\tgrade\tgrade_line\n2\t2\tC\t1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Overlap 索引"):
        waves.prepare(flow.prepared, root / "snapshot", tmp_path / "invalid", 1, bad)
    assert not (tmp_path / "invalid").exists()
    parallel.main(["first", *args])
    remote = tmp_path / "remaining"
    shutil.copytree(root / "snapshot/remaining", remote)
    child = pipe.manifest(remote)
    sig = _install(remote, child, local, digest)
    part, = child["parts"]
    pipe.write_result(remote, part, sig, [dict(cuts=[[500]], attempts=2)])
    share.pack(remote, tmp_path / "bc_4gpu_done")
    with pytest.raises(ValueError):
        parallel.main(["finish", *args])
    assert flow.heard == [4500]
    assert not (root / "rest/phrases").exists()
    assert not (root / "screened").exists()


def test_upgrade_pilot_replays_old_partial_then_resumes_both_waves(flow, tmp_path, monkeypatch):
    from bc_realign import acoustic, phrase_timing, run
    args, old, local, digest = _setup(flow, tmp_path, monkeypatch)
    base = acoustic.Models

    class Jitter(base):
        def __init__(self, cfg, device):
            super().__init__(cfg, device)
            if cfg.alignment_policy == phrase_timing.POLICY:
                self.timestamp_fix = lambda x: [100, 720, 720, 1390]

        def align(self, batch):
            values = super().align(batch)
            values[0][1]["start_ms"] = 640
            return values

    monkeypatch.setattr(acoustic, "Models", Jitter)
    options = parallel.options

    def legacy(argv):
        cfg = options(argv)
        cfg.alignment_policy = run.ALIGN_POLICY
        return cfg

    with monkeypatch.context() as m:
        m.setattr(parallel, "options", legacy)
        assert parallel.main(["first", *args])["issues"]["alignment_failed"] == 1
    # Stopped v1 process with a torn last record. Preserve it byte for byte.
    (old / "first/complete.json").unlink()
    sealed, = (old / "first/align").glob("*.jsonl")
    part = sealed.rename(sealed.with_suffix(".partial"))
    with part.open("ab") as stream:
        stream.write(b'{"unfinished"')
    before = {p: p.read_bytes() for p in old.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="旧声学策略"):
        parallel.main(["first", *args])
    with pytest.raises(SystemExit):
        parallel.options(["first", *args, "--reuse-from", str(old)])

    new = tmp_path / "bc_parallel_v2"
    common = [*args, "--reuse-from", str(old), "--root", str(new)]
    pilot = ["first", *common, "--pilot-rows", "1024"]
    finish = ["finish", *common, "--abc", str(tmp_path / "abc")]
    stats = parallel.main(pilot)
    assert stats["rows"] == 1 and stats["transitions"] == {"recovered": 1}
    assert stats["before"]["counts"]["failed"] == stats["after"]["counts"]["passed"] == 1
    assert stats["after"]["timing"]["adjusted_passed_rows"] == 1
    assert (new / "reports/pilot/comparison.json").is_file()
    assert not (new / "first/complete.json").exists()
    assert not (new / "first/phrases").exists()
    assert not (new / "snapshot").exists()
    assert not list((new / "first/align").glob("*.jsonl"))
    assert (new / "first/align" / part.name).is_file()
    assert parallel.main(pilot) == stats
    with pytest.raises(ValueError, match="首批时间戳尚未完成"):
        parallel.main(finish)
    assert parallel.main(["first", *common])["counts"]["passed"] == 1
    assert flow.heard == [4500, 4500]  # Strict baseline and pilot. No third call.

    remote = tmp_path / "remote"
    shutil.copytree(old / "snapshot/remaining", remote)
    child = pipe.manifest(remote)
    sig = _install(remote, child, local, digest)
    pipe.write_result(remote, child["parts"][0], sig, [dict(cuts=[[6]], attempts=2)])
    share.pack(remote, tmp_path / "bc_4gpu_done")
    assert parallel.main(finish)["timestamped_rows"] == 1
    assert load(new / "combined/plan.json")["alignment_policy"] == phrase_timing.POLICY
    assert load(new / "reports/all/latest.json")["timing"]["adjusted_passed_rows"] == 1
    assert flow.heard == [4500, 4500, 6000]
    assert {p: p.read_bytes() for p in old.rglob("*") if p.is_file()} == before


def test_pilot_matches_eight_shard_prefixes_and_accounts_for_every_row(tmp_path, monkeypatch):
    from bc_realign import pilot, run

    old, new = tmp_path / "bc_parallel", tmp_path / "bc_parallel_v2"
    first = old / "first"
    src = first / "phrases"
    src.mkdir(parents=True)
    (first / "align").mkdir()
    (new / "first").mkdir(parents=True)
    jobs = [dump(dict(grade="B", merged_line=i, grade_line=i, original_line=i, audio="x.wav",
                      **(dict(issue="semantic_failed") if i == 10000 else
                         dict(units=[dict(language="it", text="ciao")]))))
            for i in range(10000, 11600)]
    (src / "B.jsonl").write_bytes(b"".join(jobs))
    (src / "C.jsonl").write_bytes(b"")
    sources, parts = run.index(src, 8, None)
    plan = dict(phrases=str(src), sources=sources, parts=parts)
    (first / "plan.json").write_bytes(dump(plan))

    def write_evidence(part, path, legacy):
        with (src / "B.jsonl").open("rb") as data, path.open("wb") as out:
            data.seek(part["start"])
            while data.tell() < part["end"]:
                raw = data.readline()
                job = json.loads(raw)
                n = job["merged_line"]
                issues = ["semantic_failed"] if job.get("issue") else []
                if (legacy and n == 10001) or (not legacy and n == 10002):
                    issues = ["alignment_failed"]
                out.write(dump(dict(source_sha256=sha(raw), merged_line=n, issues=issues,
                                    words=[] if issues else [[dict(start_ms=0, end_ms=560)]])))
            if legacy:
                out.write(b'{"incomplete"')

    for part in parts:
        write_evidence(part, first / "align" / (part["name"] + ".partial"), True)

    def launch(cfg, subset):
        assert subset["partial"] and len(subset["parts"]) == 8
        (cfg.work / "align").mkdir()
        for part in subset["parts"]:
            write_evidence(part, cfg.work / "align" / (part["name"] + ".jsonl"), False)

    monkeypatch.setattr(run, "launch", launch)
    cfg = parallel.options(["first", "--reuse-from", str(old), "--root", str(new), "--pilot-rows", "1024"])
    cfg.work = new / "first"
    data = pilot.compare(cfg, plan, dict(overlap_index=False))
    assert data["rows"] == 1024
    assert data["transitions"] == dict(not_aligned=1, recovered=1, regressed=1, passed_both=1021)
    assert data["regressed_merged_lines"] == [10002]
    assert run._workload(dict(plan, partial=True, prepared=str(src)), cfg.work / "align")[1:] == (1600, 1024)
    for part in parts:
        prefix = cfg.work / "align" / (part["name"] + ".partial")
        with (src / "B.jsonl").open("rb") as original, prefix.open("r+b") as checkpoint:
            original.seek(part["start"])
            assert run.resume(original, checkpoint, part["end"]) == 128
            assert original.tell() < part["end"]

    # Changing the live baseline cannot change the 1024 sealed V2 recordings.
    for path in (first / "align").glob("*.partial"):
        path.write_bytes(b"unavailable")
    v3 = tmp_path / "bc_parallel_v3"
    cfg = parallel.options(["first", "--reuse-from", str(old), "--root", str(v3), "--pilot-rows", "1024",
                            "--pilot-reference", str(new), "--alignment-policy", "qwen_bounded_v3"])
    cfg.work = v3 / "first"
    cfg.work.mkdir(parents=True)
    next_data = pilot.compare(cfg, dict(plan, alignment_policy=cfg.alignment_policy), dict(overlap_index=False))
    assert next_data["before"] == data["after"]
    assert next_data["transitions"] == dict(not_aligned=1, failed_both=1, passed_both=1022)
    assert load(v3 / "pilot/plan.json")["parts"] == load(new / "pilot/plan.json")["parts"]
    assert load(v3 / "pilot/plan.json")["reference"]["root"] == str(new)
    assert run._workload(dict(plan, partial=True, prepared=str(src)), cfg.work / "align")[1:] == (1600, 1024)
    with pytest.raises(ValueError, match="similarity"):
        pilot.compare(cfg, dict(plan, similarity=.93), dict(overlap_index=False))
    with (new / "pilot/align" / (parts[0]["name"] + ".jsonl")).open("ab") as f:
        f.write(b"extra row\n")
    with pytest.raises(ValueError, match="多余行"):
        pilot.compare(cfg, plan, dict(overlap_index=False))


def test_v3_reference_requires_isolated_roots_and_pilot(tmp_path):
    old, source, new = (tmp_path / name for name in ("original", "source", "next"))
    args = ["first", "--reuse-from", str(old), "--pilot-reference", str(source)]
    with pytest.raises(SystemExit):
        parallel.options([*args, "--root", str(new)])
    for invalid in [source, source / "trial", tmp_path]:
        with pytest.raises(SystemExit):
            parallel.options([*args, "--root", str(invalid), "--pilot-rows", "1024"])


def test_v3_first_resume_and_finish_with_v2_sealed_comparison(flow, tmp_path, monkeypatch):
    from bc_realign import phrase_timing

    args, root, _, _ = _setup(flow, tmp_path, monkeypatch, closed=True)
    v2, v3 = tmp_path / "bc_parallel_v2", tmp_path / "bc_parallel_v3"
    parallel.main(["first", *args])
    common = [*args, "--reuse-from", str(root)]
    v2_data = parallel.main(["first", *common, "--root", str(v2), "--pilot-rows", "1024"])
    previous = {p: p.read_bytes() for d in (root, v2) for p in d.rglob("*") if p.is_file()}
    target = [*common, "--root", str(v3), "--alignment-policy", phrase_timing.BOUNDED]
    cmd = ["first", *target, "--pilot-reference", str(v2), "--pilot-rows", "1024"]
    comparison = parallel.main(cmd)
    assert comparison["before"] == v2_data["after"]
    assert comparison["rows"] == 2 and comparison["transitions"] == dict(not_aligned=1, passed_both=1)
    assert parallel.main(cmd) == comparison
    assert flow.heard == [4500, 4500, 4500]
    with pytest.raises(ValueError, match="alignment-policy"):
        parallel.main(["first", *common, "--root", str(v3)])
    parallel.main(["first", *target])
    assert parallel.main(["finish", *target, "--abc", str(tmp_path / "abc")])["timestamped_rows"] == 1
    assert load(v3 / "combined/plan.json")["alignment_policy"] == phrase_timing.BOUNDED
    assert flow.heard == [4500, 4500, 4500]
    assert previous == {p: p.read_bytes() for d in (root, v2) for p in d.rglob("*") if p.is_file()}


def test_pilot_rejects_checkpoint_from_different_input(flow, tmp_path, monkeypatch):
    args, old, _, _ = _setup(flow, tmp_path, monkeypatch)
    parallel.main(["first", *args])
    path, = (old / "first/align").glob("*.jsonl")
    path.write_bytes(dump(dict(source_sha256="stale")))
    new = tmp_path / "new"
    with pytest.raises(ValueError, match="旧声学断点与短语不一致"):
        parallel.main(["first", *args, "--reuse-from", str(old), "--root", str(new), "--pilot-rows", "1"])
    assert flow.heard == [4500]
    assert not (new / "first/align").exists()


def test_pending_seed_carries_reason_round_and_attempts_only_once(hosts, tmp_path):
    eight, four, parts, child, sig, other = hosts
    snapshot = tmp_path / "snapshot"
    pipe.write_result(eight, parts[4], sig, [OK, PENDING, OK])
    pipe.write_result(four, child[1], other, [OK, OK, OK])
    share.pack(four, tmp_path / "packed")
    handoff.split(eight, tmp_path / "packed", snapshot, workers=1)
    remote = tmp_path / "compact"
    shutil.copytree(snapshot / "remaining", remote)
    (remote / "answers").mkdir()
    part = pipe.manifest(remote)["parts"][0]

    class Generator:
        def generate(self, jobs, reasons, rounds):
            assert reasons == ["retry", "", ""]
            assert rounds == [1, 0, 0]
            return [OK] * 3

    stats = pipe.infer_batch(remote, [part], "test", Generator(), False, backlog=[])
    assert stats["sent"] == 3 and stats["passed"] == 3
    assert pipe.read_result(remote, part, "test") == [dict(OK, attempts=2), OK, OK]
    assert pipe.infer_batch(remote, [part], "test", Generator(), False, backlog=[])["sent"] == 0
