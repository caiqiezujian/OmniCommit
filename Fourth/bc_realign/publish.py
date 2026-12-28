"""Restore mixed WAV references and publish complete, verified runs in ABC order."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
import restore_bc_audio as audio


def _verify(realigned, counts, expected_digest):
    """Status is in B then C order. Keep only one flag byte per verified row."""
    digest = hashlib.sha256()
    flags = {}
    with (realigned / "status.jsonl").open("rb") as status:
        for grade in "BC":
            flags[grade] = bytearray()
            with (realigned / f"{grade}.jsonl").open("rb") as rows:
                for pos, raw in enumerate(rows, 1):
                    line = status.readline()
                    digest.update(line)
                    item = json.loads(line)
                    if (not isinstance(item, dict) or item.get("grade") != grade
                            or type(item.get("grade_line")) is not int or item["grade_line"] != pos
                            or type(item.get("ok")) is not bool or not raw.endswith(b"\n")
                            or item.get("sha256") != hashlib.sha256(raw).hexdigest()):
                        raise ValueError(f"status.jsonl 与重标结果 {grade} 第 {pos} 行不符")
                    flags[grade].append(item["ok"])
            if len(flags[grade]) != counts[grade]:
                raise ValueError(f"{grade}.jsonl 行数与 prepare 不符")
        if status.readline() or digest.hexdigest() != expected_digest:
            raise ValueError("status.jsonl 有多余记录或校验值不符")
    return flags


def _merge(abc, prepared, restored, stage, counts, flags, routes=None):
    seen = dict.fromkeys("ABC", 0)
    published = dict.fromkeys("ABC", 0)
    with ExitStack() as stack:
        readers = {g: stack.enter_context(((abc if g == "A" else restored) / f"{g}.jsonl").open("rb"))
                   for g in "ABC"}
        index = stack.enter_context((abc / "index.tsv").open(encoding="utf-8-sig"))
        mapping = stack.enter_context((prepared / audio.MAP).open("rb"))
        main = stack.enter_context((stage / "timestamped.jsonl").open("wb"))
        pending = stack.enter_context((stage / "pending.jsonl").open("wb"))
        route = routes.writer(stage, stack, main) if routes is not None else None
        if index.readline().rstrip("\r\n") != "line\tgrade\tgrade_line\treasons":
            raise ValueError("index.tsv 表头不符")
        for line, fields in enumerate(index, 1):
            parts = fields.split("\t", 3)
            if len(parts) != 4 or parts[0] != str(line) or parts[1] not in seen:
                raise ValueError(f"index.tsv 缺行或错序，预期第 {line} 条")
            grade = parts[1]
            seen[grade] += 1
            pos = seen[grade]
            if parts[2] != str(pos) or pos > counts[grade]:
                raise ValueError(f"index.tsv 组内行号错误，预期 {grade} 第 {pos} 行")
            raw = readers[grade].readline()
            if not raw.strip():
                raise ValueError(f"{grade}.jsonl 缺少第 {pos} 行")
            ok = True
            if grade != "A":
                entry = json.loads(mapping.readline())
                if (entry["line"], entry["grade"], entry["grade_line"]) != (line, grade, pos):
                    raise ValueError(f"audio_map.jsonl 与 index.tsv 第 {line} 条不符")
                # restore accepts reordered rows. Publishing by index requires
                # each restored path to be in its original slot as well.
                if audio.audio(json.loads(raw)) != (entry["background_audio"] or entry["clean_audio"]):
                    raise ValueError(f"{grade} 第 {pos} 行恢复后的音频路径与原顺序不符")
                ok = flags[grade][pos - 1]
            sink = main if ok else pending
            if ok and route is not None:
                sink = route(line, grade, pos)
            sink.write(raw if raw.endswith(b"\n") else raw + b"\n")
            published[grade] += int(sink is main)
        if seen != counts or mapping.readline() or any(reader.readline() for reader in readers.values()):
            raise ValueError("index.tsv、分组清单、映射与 prepare 行数不符")
    return published


def publish(abc: Path, prepared: Path, realigned: Path, output: Path, workers: int, *, screen=None):
    """Verify all clean rows before path restoration. Publish by one directory rename."""
    if output.exists() or output.is_symlink() or workers < 1:
        raise ValueError("请指定新输出目录和正整数 workers")
    inputs = [abc / "index.tsv", abc / "A.jsonl", prepared / "summary.json", prepared / audio.MAP,
              realigned / "summary.json", realigned / "status.jsonl", realigned / "B.jsonl", realigned / "C.jsonl"]
    if screen is not None:
        inputs.append(realigned / "word_timestamps.jsonl")
    before = [audio.version(p) for p in inputs]
    source = json.loads((prepared / "summary.json").read_bytes())
    run = json.loads((realigned / "summary.json").read_bytes())
    if run.get("partial") is not False or run.get("audio_map_sha256") != source["audio_map_sha256"]:
        raise ValueError("不能发布部分重标结果或与 prepare 映射不符的结果")
    if source.get("abc") and Path(source["abc"]).exists() and not abc.samefile(source["abc"]):
        raise ValueError("ABC 目录与 prepare 使用的目录不符")
    counts = {g: source["counts"].get(g, 0) for g in "ABC"}
    flags = _verify(realigned, counts, run["status_sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".bc_publish_") as tmp:
        restored, stage = Path(tmp) / "restored", Path(tmp) / "result"
        stage.mkdir()
        routes = screen(abc, realigned, stage, counts, flags, workers) if screen is not None else None
        audio.run(SimpleNamespace(command="restore", prepared=prepared, aligned=realigned,
                                  output=restored, workers=workers))
        published = _merge(abc, prepared, restored, stage, counts, flags, routes)
        pending = {"A": 0, **{g: flags[g].count(0) for g in "BC"}}
        summary = dict(counts=counts, published=published, pending=pending,
                       timestamped_rows=sum(published.values()), pending_rows=sum(pending.values()),
                       audio_map_sha256=run["audio_map_sha256"], status_sha256=run["status_sha256"])
        if routes is not None:
            routes.complete(summary)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if before != [audio.version(p) for p in inputs]:
            raise ValueError("发布期间输入发生变化")
        if output.exists() or output.is_symlink():
            raise ValueError(f"输出目录已存在 {output}")
        stage.rename(output)
    return summary
