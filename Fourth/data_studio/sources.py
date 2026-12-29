"""Read completed align shards or a timestamped JSONL without republishing a wave."""
from __future__ import annotations

import hashlib
import math
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
import re
import struct
import sys

import orjson

FOURTH = Path(__file__).resolve().parents[1]
for base in (FOURTH, FOURTH / "Data-Scripts"):
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))

DEFAULT_ROOT = FOURTH / "datasets/1224/bc_parallel_switch"
VERSION = 2
CHUNK = 12 * 1024 * 1024
TAGS = re.compile(r"^(?:<([^<>]+)>){1,2}")
SPEAKER = re.compile(r"^spk\d+$", re.I)


def load(path):
    return orjson.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audio_name(row):
    paths = row.get("audios")
    if isinstance(paths, list) and len(paths) == 1:
        path = paths[0]
    else:
        path = row.get("audio")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("需要单个 audios 路径或 audio 字段")
    return path


def read_at(f, pos):
    if f.tell() != pos:
        f.seek(pos)
    return f.readline()


def fingerprint(f):
    stat = f.stat()
    return str(f), stat.st_size, stat.st_mtime_ns


@dataclass
class Source:
    key: str
    title: str
    path: Path
    audio_root: Path
    plan: dict = field(default_factory=dict)
    provenance: Path | None = None
    final: bool = False
    total: int | None = None
    signature: str = ""

    @property
    def shards(self):
        return self.path.name == "plan.json"

    def files(self):
        yield self.path
        if self.provenance:
            yield self.provenance
        if self.shards:
            for grade in sorted({p["grade"] for p in self.plan["parts"]}):
                yield Path(self.plan["phrases"]) / (grade + ".jsonl")
                yield Path(self.plan["prepared"]) / (grade + ".jsonl")
                yield Path(self.plan["source_index"]["path"]) / grade
                if "overlap_overlay" in self.plan:
                    yield Path(self.plan["overlap_overlay"]["path"]) / grade
            for part in self.plan["parts"]:
                yield self.aligned(part["name"])

    def aligned(self, name):
        if not re.fullmatch(r"[BC]-\d+", name):
            raise ValueError(f"分片名无效 {name!r}")
        return self.path.parent / "align" / (name + ".jsonl")

    def stamp(self):
        entries = [fingerprint(p) for p in self.files()]
        return sha(orjson.dumps((VERSION, self.key, str(self.audio_root), self.final, entries)))


def discover(root=DEFAULT_ROOT, jsonl=None, audio_root=None, provenance=None):
    """The optional neighbouring export map is sparse. A single JSONL needs no plan."""
    root = Path(root).resolve()
    plan_file = root / "first/plan.json"
    same_root = not jsonl or Path(jsonl).resolve().parent.parent == root or provenance
    plan = load(plan_file) if same_root and plan_file.is_file() else {}
    sources, warnings = {}, []
    folder = Path(audio_root or plan.get("audio_root") or ".").resolve()

    def add(source):
        try:
            source.signature = source.stamp()
        except FileNotFoundError as exc:
            warnings.append(f"{source.title} 缺少 {exc.filename}")
            return
        sources[source.key] = source

    def export(key, title, path, adjacent=False):
        path = Path(path).resolve()
        meta = path.with_name("summary.json")
        info = load(meta) if meta.is_file() and path.name == "timestamped.jsonl" else {}
        mapping = path.with_name("provenance.jsonl")
        if provenance and key == "file":
            mapping = Path(provenance).resolve()
        elif not (mapping.is_file() and (adjacent or path.name == "timestamped.jsonl")):
            mapping = None
        # A missing suffix of a partly copied B/C map would mislabel B/C rows as A.
        if mapping and mapping.is_file() and "identity" in info:
            expected = info.get("files", {}).get("provenance.jsonl")
            if expected and mapping.stat().st_size != expected[0]:
                warnings.append(f"{mapping} 大小与导出汇总不同，仅展示当前标注，暂不关联来源。")
                mapping = None
        full = bool(mapping and info.get("final") is True and "bc_outcomes" in info)
        base = folder if (audio_root or adjacent or path.parent.parent == root) else path.parent
        add(Source(key, title, path, base, plan if mapping else {}, mapping, full,
                   info.get("timestamped_rows") if "identity" in info else None))

    if jsonl:
        export("file", Path(jsonl).name, jsonl)
    else:
        if plan and plan.get("parts") and plan.get("source_index") and plan.get("phrases"):
            index = Path(plan["phrases"]) / "index.json"
            info = load(index) if index.is_file() else {}
            add(Source("first", "首批八卡 · B/C", plan_file, folder, plan, total=info.get("rows")))
        for key, title in (("final", "全量 · A/B/C"), ("first_export", "首批导出 · B/C")):
            path = root / key / "timestamped.jsonl"
            if path.is_file():
                export(key, title, path, True)
    if not sources:
        detail = "，".join(warnings) or f"没有在 {root} 找到 first/plan.json 或导出的 timestamped.jsonl"
        raise ValueError(detail + "。可用 --jsonl 指定独立文件")
    return sources, warnings


class Readers(ExitStack):
    def __init__(self):
        super().__init__()
        self.handles = {}

    def open(self, path):
        if path not in self.handles:
            self.handles[path] = self.enter_context(path.open("rb"))
        return self.handles[path]

    def original(self, plan, job):
        grade, n = job["grade"], job["grade_line"]
        if grade not in ("B", "C") or n < 1:
            raise ValueError("原始分组索引无效")
        index = self.open(Path(plan["source_index"]["path"]) / grade)
        pos = (n - 1) * 8
        if index.tell() != pos:
            index.seek(pos)
        offset, = struct.unpack("<Q", index.read(8))
        raw = read_at(self.open(Path(plan["prepared"]) / (grade + ".jsonl")), offset)
        if job.get("source_sha256") and sha(raw) != job["source_sha256"]:
            raise ValueError(f"{grade} 第 {n} 行原始数据与切分摘要不一致")
        old = orjson.loads(raw)
        if audio_name(old) != (job.get("audio") or job.get("clean_audio")):
            raise ValueError(f"{grade} 第 {n} 行音频映射不匹配")
        return old

    def pair(self, source, part, offset, phrase_offset):
        result = self.open(source.aligned(part))
        phrases = self.open(Path(source.plan["phrases"]) / (part[0] + ".jsonl"))
        raw = read_at(phrases, phrase_offset)
        job, ev = orjson.loads(raw), orjson.loads(read_at(result, offset))
        if (ev["merged_line"] != job["merged_line"] or job["grade"] != part[0]
                or sha(raw) != ev["source_sha256"]):
            raise ValueError(f"{part} 切分与对齐结果不匹配，字节位置 {offset}")
        return job, ev


def timed(row):
    """Expose the actual innermost spans, including time gaps and literal whitespace."""
    result = []
    stamps = row["timestamps"]
    if stamps and all(type(t.get("index")) is int for t in stamps):
        stamps = sorted(stamps, key=lambda t: t["index"])
    term = "messages" not in row and "audio" in row and ("术语" in row or "term" in row)
    fallback_lang = row.get("language") or ("zh" if term else "?")
    fallback_speaker = row.get("speaker") or ("spk1" if term else "—")
    segments = None
    for i, parent in enumerate(stamps, 1):
        children = parent.get("spans") or [parent]
        for j, item in enumerate(children, 1):
            start, end = item["start_ms"], item["end_ms"]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)):
                raise ValueError(f"第 {i} 段起止时间无效")
            text = item.get("text") or item.get("source_text") or ""
            if not text and item is parent and row.get("output"):
                if segments is None:
                    output = row["output"]
                    if isinstance(output, str):
                        output = orjson.loads(output)
                    segments = output.get("segments") or []
                if len(segments) >= i:
                    text = segments[i-1].get("source_text") or ""
            lang = item.get("language")
            speaker = item.get("speaker")
            tags = TAGS.match(text)
            if tags:
                for tag in re.findall(r"<([^<>]+)>", tags[0]):
                    if SPEAKER.match(tag):
                        speaker = speaker or tag
                    else:
                        lang = lang or tag
                text = text[tags.end():]
            plain = item.get("text_plain") or text
            if not isinstance(plain, str) or not plain:
                raise ValueError(f"第 {i} 段缺少正文")
            result.append(dict(
                id=len(result) + 1, start=start, end=end,
                text=plain, lang=str(lang or parent.get("language") or fallback_lang).lower(),
                speaker=str(speaker or parent.get("speaker") or fallback_speaker),
                parent=i, span=j if parent.get("spans") else None,
                backend=item.get("backend") or parent.get("backend") or "",
            ))
    return result


def outcome(ev):
    return ev.get("switch_check", {}).get("outcome") or ("pending" if ev.get("issues") else "new")


def shard_phrases(job, ev):
    """The index needs only unit edges. Detail/recast use precut.rebuild in full."""
    units = ev.get("resolved_units", job.get("units", []))
    groups = ev.get("words", [])
    if len(units) != len(groups):
        raise ValueError("切分和时间戳数目不一致")
    return [dict(start=w[0]["start_ms"], end=w[-1]["end_ms"], lang=u["language"].lower(),
                 speaker=u["speaker"], text=u["text"]) for u, w in zip(units, groups)]


def evidence(source, data):
    """Resolve just the selected recording, never a new export on disk."""
    with Readers() as reader:
        old, meta, problem = None, {}, ""
        if source.shards:
            job, ev = reader.pair(source, data["part"], data["pos"], data["aux"])
            old = reader.original(source.plan, job)
            meta = dict(job, runs=ev.get("runs", []), check=ev.get("switch_check", {}),
                        issues=ev.get("issues", []), timing=ev.get("native_check", {}))
            meta["detail"] = ev.get("detail") or job.get("detail") or ""
            if ev.get("issues") or outcome(ev) == "pending":
                row, old = old, None
                problem = "此条待复核，仅显示原标注。" + str(meta["detail"])
            elif ev.get("retained_row"):
                row = old
            else:
                from bc_realign import precut
                row = precut.rebuild(old, job, ev)
        else:
            row = orjson.loads(read_at(reader.open(source.path), data["pos"]).removeprefix(b"\xef\xbb\xbf"))
            if data["aux"] is not None:
                meta = orjson.loads(read_at(reader.open(source.provenance), data["aux"]))
                verify_origin(meta, data["id"], row)
                if source.plan.get("source_index"):
                    try:
                        old = reader.original(source.plan, meta)
                        if ("".join(x["text"] for x in timed(old)) !=
                                "".join(x["text"] for x in timed(row))):
                            raise ValueError("旧数据与导出正文不同")
                    except (OSError, ValueError, KeyError, struct.error, TypeError, AttributeError) as exc:
                        problem, old = f"无法读取对应原标注。{exc}", None
        if audio_name(row) != data["path"]:
            raise ValueError("音频路径已变化，请重启以重新索引")
        return row, old, meta, problem


def verify_origin(meta, number, row):
    if (meta["timestamped_line"] != number or meta["grade"] not in ("B", "C")
            or (meta.get("background_audio") or meta["clean_audio"]) != audio_name(row)):
        raise ValueError(f"provenance 与第 {number} 条时间戳不匹配")
