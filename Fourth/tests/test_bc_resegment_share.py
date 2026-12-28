"""Check transport and collision handling without a GPU."""
import argparse
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from bc_realign import resegment as pipe, resegment_share as share

OK = dict(attempts=1, cuts=[[5]])
ALTERNATE = dict(attempts=1, cuts=[[2, 5]])
PENDING = dict(attempts=1, error="retry", pending=True, retry_round=1)
FINAL = dict(attempts=2, error="exhausted")


@pytest.fixture
def hosts(tmp_path, monkeypatch):
    primary, second = tmp_path / "eight", tmp_path / "four"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(b"{}")
    (model / "a.safetensors").write_bytes(b"0123")
    monkeypatch.setattr(pipe, "PART_SIZE", 3)
    source = tmp_path / "merged.jsonl"
    line = pipe.dump(dict(audios=["/a.wav"], messages=[dict(role="assistant", content="<zh><spk1>今天开会。")]))
    source.write_bytes(line * 27 + pipe.dump({"_abc_error": "bad"}) + line)
    info = pipe.prepare(source, primary, workers=1)
    local, digest = share.model_identity(model)
    cfg = dict(manifest=pipe.sha(pipe.dump(info)), code=pipe.code_id(), **local,
               tp=2, max_model_len=8192, retries=1)
    sig = pipe.sha(pipe.dump(cfg))
    (primary / "inference.json").write_bytes(pipe.dump(cfg))
    (primary / "answers").mkdir()
    for part in info["parts"][:4]:
        pipe.write_result(primary, part, sig, [OK] * 3)
    sub = share.export(primary, second)
    assert sub["invalid"] == 1 and sub["jobs"] == 4
    assert [p["original"] for p in sub["parts"]] == ["000009.jsonl", "000008.jsonl"]
    cfg["manifest"] = pipe.sha(pipe.dump(sub))
    (second / "inference.json").write_bytes(pipe.dump(cfg))
    (second / "verified.json").write_bytes(pipe.dump(dict(**local, model_hash=digest)))
    (second / "answers").mkdir()
    return primary, second, info["parts"], sub["parts"], sig, pipe.sha(pipe.dump(cfg))


def test_pack_during_retry_overlap_partial_and_repeat(hosts, tmp_path):
    main, helper, parts, small, sig, sub_sig = hosts
    target = tmp_path / "back"
    source = pipe.read_part(main, parts[-1])[0]
    invalid = dict(attempts=0, source_error=True, error=source["error"])
    pipe.write_result(helper, small[0], sub_sig, [invalid, PENDING])
    (helper / "answers/000001.tmp").write_bytes(b"still running")
    with pipe.exclusive(helper):
        share.pack(helper, target)
    assert not (target / "inputs").exists()
    assert not (target / "answers/000001.tmp").exists()
    assert share.check(main, target)["missing"] == 5
    with pipe.exclusive(main):
        with pytest.raises(ValueError, match="独占"):
            share.merge(main, target, workers=1)
    stats = share.merge(main, target, workers=1)
    assert stats["pending"] == 1 and stats["remaining"] == 16
    assert pipe.read_result(main, parts[-1], sig) == [invalid, PENDING]
    pipe.write_result(helper, small[0], sub_sig, [invalid, OK])
    pipe.write_result(helper, small[1], sub_sig, [ALTERNATE, OK, FINAL])
    pipe.write_result(main, parts[-2], sig, [OK, FINAL, OK])
    for p in parts[4:-2]:
        pipe.write_result(main, p, sig, [OK] * 3)
    stats = share.check(main, helper)
    assert stats["overlap"] == 2 and stats["remaining"] == stats["missing"] == 0
    updated = share.merge(main, helper, workers=1)
    assert stats == updated and updated["passed"] == 28
    assert pipe.read_result(main, parts[-2], sig) == [OK, OK, OK]
    assert pipe.read_result(main, parts[-1], sig) == [invalid, OK]
    assert share.merge(main, helper, workers=1)["changed"] == 0
    assert not list(pipe.work_batches(main, pipe.manifest(main), sig, False, 1024))


@pytest.mark.parametrize("bad", ["cuts", "digest", "mapping", "parent", "retry"])
def test_rejected_import_installs_nothing(hosts, bad):
    main, helper, parts, small, sig, sub_sig = hosts
    before = {p.name: p.read_bytes() for p in (main / "answers").glob("*")}
    invalid = dict(attempts=0, source_error=True, error=pipe.read_part(main, parts[-1])[0]["error"])
    manifest = pipe.manifest(helper)
    if bad == "parent":
        manifest["share"]["parent"] = "other-job"
    elif bad == "mapping":
        manifest["parts"][1]["original"] = manifest["parts"][0]["original"]
    (helper / "manifest.json").write_bytes(pipe.dump(manifest))
    cfg = pipe.load(helper / "inference.json")
    cfg["manifest"] = pipe.sha(pipe.dump(manifest))
    (helper / "inference.json").write_bytes(pipe.dump(cfg))
    sub_sig = pipe.sha(pipe.dump(cfg))
    result = {"cuts": dict(OK, cuts=[[6]]), "retry": dict(PENDING, retry_round=3)}.get(bad, OK)
    pipe.write_result(helper, small[1], sub_sig, [OK] * 3)
    pipe.write_result(helper, small[0], sub_sig, [invalid, result])
    if bad == "digest":
        (helper / "answers" / small[0]["name"]).write_bytes(b"{}\n{}\n")
    with pytest.raises(ValueError):
        share.merge(main, helper, workers=1)
    assert before == {p.name: p.read_bytes() for p in (main / "answers").glob("*")}


def test_refuse_other_weights_even_for_equal_size_and_same_name(hosts, tmp_path):
    main, helper, *_ = hosts
    foreign = tmp_path / "alternative"
    foreign.mkdir()
    (foreign / "config.json").write_bytes(b"{}")
    (foreign / "a.safetensors").write_bytes(b"3210")
    with pytest.raises(ValueError, match="内容不同"):
        share.run(argparse.Namespace(work=helper, model=foreign))
    with pytest.raises(ValueError, match="目录外面"):
        share.export(main, main / "bad")
    with pytest.raises(ValueError, match="最多可导出"):
        share.export(main, tmp_path / "toomany", 6)


def test_skip_in_progress_and_noncontiguous_shards(hosts, tmp_path):
    main, helper, parts, _, sig, _ = hosts
    pipe.write_result(main, parts[8], sig, [PENDING, OK, OK])
    (main / "answers/000009.tmp").write_bytes(b"...")
    # Make room before the tail by simulating a fresh run with a sparse answer.
    for p in parts[:3]:
        (main / "answers" / p["name"]).unlink()
    subset = share.export(main, tmp_path / "separate")
    assert [p["original"] for p in subset["parts"]] == ["000007.jsonl", "000006.jsonl", "000005.jsonl"]
