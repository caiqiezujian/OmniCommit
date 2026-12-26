"""Synthetic, WAV-free publish tests using the real path restoration code."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign.publish import publish


def encoded(item):
    return (json.dumps(item, ensure_ascii=False) + "\n").encode()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_status(realigned, status):
    (realigned / "status.jsonl").write_bytes(b"".join(map(encoded, status)))
    path = realigned / "summary.json"
    meta = json.loads(path.read_bytes())
    meta["status_sha256"] = digest(realigned / "status.jsonl")
    path.write_bytes(encoded(meta))


@pytest.fixture
def corpus(tmp_path):
    abc, prepared, realigned, output = (tmp_path / d for d in ("abc", "prepared", "realigned", "release"))
    for path in (abc, prepared, realigned):
        path.mkdir()
    index = ["line\tgrade\tgrade_line\treasons\n"]
    mapping, status = [], []
    groups = {g: [] for g in "ABC"}
    for i, grade in enumerate("CABACB", 1):
        pos = len(groups[grade]) + 1
        index.append(f"{i}\t{grade}\t{pos}\t\n")
        record = dict(id=i, audios=[f"{i}.wav"], annotation="原文" if grade == "A" else "重标")
        if grade != "A":
            mixed = f"mixed/{i}.wav" if i in (1, 3, 6) else None
            if mixed is not None:
                record["_bc_audio"] = dict(original_line=i + 2, background_audio=mixed)
            mapping.append(dict(line=i, original_line=i + 2, grade=grade, grade_line=pos,
                                clean_audio=record["audios"][0], background_audio=mixed))
            status.append(dict(grade=grade, grade_line=pos, ok=i not in (3, 5),
                               sha256=hashlib.sha256(encoded(record)).hexdigest()))
        groups[grade].append(encoded(record))
    (abc / "index.tsv").write_bytes("".join(index).encode())
    for grade, lines in groups.items():
        ((abc if grade == "A" else realigned) / f"{grade}.jsonl").write_bytes(b"".join(lines))
    (prepared / "audio_map.jsonl").write_bytes(b"".join(map(encoded, mapping)))
    sha = digest(prepared / "audio_map.jsonl")
    (prepared / "summary.json").write_bytes(encoded(dict(abc=str(abc), counts=dict(A=2, B=2, C=2),
                                                        audio_map_sha256=sha)))
    (realigned / "summary.json").write_bytes(encoded(dict(partial=False, audio_map_sha256=sha)))
    write_status(realigned, sorted(status, key=lambda s: s["grade"]))
    return abc, prepared, realigned, output


def test_publish_interleaves_kept_and_pending_with_mixed_paths(corpus, tmp_path):
    abc, _, _, out = corpus
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    report = publish(*corpus, workers=2)
    assert json.loads((out / "summary.json").read_bytes()) == report
    assert report["timestamped_rows"] == 4 and report["pending_rows"] == 2
    assert report["published"] == {"A": 2, "B": 1, "C": 1}
    main, pending = rows(out / "timestamped.jsonl"), rows(out / "pending.jsonl")
    assert [r["id"] for r in main] == [1, 2, 4, 6]
    assert main[1:3] == rows(abc / "A.jsonl")
    assert [r["id"] for r in pending] == [3, 5]
    assert [r["audios"][0] for r in main + pending] == [
        "mixed/1.wav", "2.wav", "4.wav", "mixed/6.wav", "mixed/3.wav", "5.wav",
    ]
    assert all("_bc_audio" not in r for r in main + pending)
    assert all(p.read_bytes() == content for p, content in before.items())
    with pytest.raises(ValueError):
        publish(*corpus, workers=1)


@pytest.mark.parametrize("fault", ["partial", "wrong_map", "status_digest", "row_digest", "status_order",
                                   "status_extra", "status_bool", "index", "A_extra", "map_order", "row_order"])
def test_invalid_manifests_never_publish_partial_files(corpus, fault):
    abc, prepared, realigned, output = corpus
    summary = realigned / "summary.json"
    statuses = rows(realigned / "status.jsonl")
    if fault == "partial":
        summary.write_bytes(summary.read_bytes().replace(b"false", b"true"))
    elif fault == "wrong_map":
        summary.write_bytes(encoded(dict(json.loads(summary.read_bytes()), audio_map_sha256="other")))
    elif fault == "status_digest":
        path = realigned / "status.jsonl"
        path.write_bytes(path.read_bytes().replace(b"false", b"true", 1))
    elif fault == "row_digest":
        path = realigned / "B.jsonl"
        path.write_bytes(path.read_bytes().replace(b"\n", b" \n", 1))
    elif fault.startswith("status_"):
        if fault == "status_order":
            statuses.reverse()
        elif fault == "status_extra":
            statuses.append(statuses[-1])
        else:
            statuses[0]["ok"] = 1
        write_status(realigned, statuses)
    elif fault == "index":
        path = abc / "index.tsv"
        path.write_bytes(path.read_bytes().replace(b"\tB\t1\t", b"\tB\t2\t"))
    elif fault == "A_extra":
        path = abc / "A.jsonl"
        path.write_bytes(path.read_bytes() + b"{}\n")
    elif fault == "map_order":
        path = prepared / "audio_map.jsonl"
        path.write_bytes(b"".join(reversed(path.read_bytes().splitlines(keepends=True))))
        for meta in (prepared / "summary.json", summary):
            meta.write_bytes(encoded(dict(json.loads(meta.read_bytes()), audio_map_sha256=digest(path))))
    elif fault == "row_order":
        path = realigned / "B.jsonl"
        path.write_bytes(b"".join(reversed(path.read_bytes().splitlines(keepends=True))))
        statuses[0]["sha256"], statuses[1]["sha256"] = statuses[1]["sha256"], statuses[0]["sha256"]
        write_status(realigned, statuses)
    with pytest.raises(ValueError):
        publish(*corpus, workers=1)
    assert not output.exists()
    assert not list(output.parent.glob(".bc_publish_*"))
