#!/usr/bin/env bash
docker exec -i -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb python3 -u - <<'PY'
from pathlib import Path
import orjson as j
from bc_realign.resegment import new_dir

src = Path("datasets/1230/train_pipeline/v2/final")
dst = src.parent / "new_data"
train, origins = src / "train.jsonl", src / "origins.jsonl"
meta = j.loads((src / "summary.json").read_bytes())

def check():
    for p in (train, origins):
        s = p.stat()
        if [s.st_size, s.st_mtime_ns] != meta["files"][p.name]:
            raise ValueError(f"{p} 与构建记录不一致")

check()
seen, hints, mixed, n = set(), 0, 0, 0
with (
    new_dir(dst) as d, train.open("rb") as a, origins.open("rb") as b,
    (d / "train.jsonl").open("xb") as out, (d / "mapping.jsonl").open("xb") as idx,
):
    for n, (raw, line) in enumerate(zip(a, b, strict=True), 1):
        o = j.loads(line)
        if o["train_line"] != n:
            raise ValueError(f"来源索引错位，第 {n} 行")
        if n % 500000 == 0:
            print(f"已扫描 {n:,} 条，提取 {len(seen):,} 条")
        if o.get("source_batch") != "1230/new_data":
            continue
        k = o["source_batch_line"]
        if o["source"] != "main" or k in seen:
            raise ValueError(f"来源异常，第 {n} 行")
        seen.add(k)
        has_hint = any(m["role"] == "user" and m["content"].startswith("Entity Reference:")
                       for m in j.loads(raw)["messages"])
        hints += has_hint
        mixed += "mix_widths" in o
        out.write(raw)
        idx.write(j.dumps(dict(o, subset_line=len(seen), has_hint=has_hint)) + b"\n")
    check()
    if not seen or n != meta["counts"]["rows"]:
        raise ValueError("没有匹配记录或总行数异常")
print(f"已提取 {len(seen):,} 条，已有干预 {hints:,} 条，混合分块 {mixed:,} 条。输出 {dst}")
if seen != set(range(1, 3684)):
    print("注意，批次行号未完整对应 1 至 3683，已按实际进入 train 的记录导出。")
PY
