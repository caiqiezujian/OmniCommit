#!/usr/bin/env python3
"""用混音前的 WAV 重新标注 B/C，再将新标注配回混音 WAV。

prepare 读取 ABC 目录、混音前全量 JSONL、当时使用的 shorten 清单和新输出目录。
restore 读取 prepare 目录、重标后的 B/C 所在目录和新输出目录。
两个阶段均只处理清单。无需模型、音频库或访问 WAV，详见 restore_bc_audio.md。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_codeswitch_background import match_rows, ordered, scan, version


GRADES = "BC"
MARKER = "_bc_audio"
MAP = "audio_map.jsonl"
BATCH_BYTES = 1024 * 1024
MIX_NAME = re.compile(r"(\d{9,})_[0-9a-f]{20}\.wav")


def encode(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def find_shortened(path):
    if path.is_dir():
        files = sorted(path.rglob("*.shortened.jsonl"))
        if len(files) != 1:
            raise ValueError(f"{path} 下找到 {len(files)} 份 *.shortened.jsonl，"
                             f"请将该参数改为当时混音用的那份文件的完整路径。候选 {files[:5]}")
        path = files[0]
    if not path.is_file():
        raise ValueError(f"找不到 shorten 文件 {path}")
    return path


def audio(row):
    paths = row.get("audios")
    if isinstance(paths, list) and len(paths) == 1 and isinstance(paths[0], str):
        return paths[0]
    # 单语数据和部分 C 类可能只有 audio 或没有有效音频字段。混音程序不会改这些行。
    return row.get("audio") if isinstance(row.get("audio"), str) else None


def mixed_path(row):
    paths = row.get("audios")
    if not (isinstance(paths, list) and len(paths) == 1 and isinstance(paths[0], str) and paths[0]):
        raise ValueError("混音记录应有唯一的 audios[0]")
    return paths[0]


def prepare_batch(batch, root):
    for_output = []
    for info, expected, actual in batch:
        grade, pos, number = info["grade"], info["grade_line"], info["original_line"]
        try:
            row = json.loads(actual)
            if MARKER in row:
                raise ValueError(f"已有 {MARKER}，请使用原始 ABC 结果")
            clean, background = audio(row), None
            if actual.rstrip(b"\r\n") != expected.rstrip(b"\r\n"):
                before = json.loads(expected)
                if before != row:
                    # publish 只会替换顶层 audios，正文、嵌套来源及所有坐标都应与选中行相等。
                    clean, background = mixed_path(before), mixed_path(row)
                    name = MIX_NAME.fullmatch(background.replace("\\", "/").rsplit("/", 1)[-1])
                    if not name or name[1] != f"{number:09d}":
                        raise ValueError("混音文件编号和全量原行不符，请检查 index.tsv 和数据版本")
                    if not os.path.isabs(clean):
                        clean = os.path.abspath(os.path.join(root, clean))
                    before["audios"] = row["audios"]
                    if before != row or clean == background:
                        raise ValueError("正文、时间戳或来源与混音前不一致，请核对全量和 shorten 清单")
                    row["audios"] = [clean]
                    row[MARKER] = {"original_line": number, "background_audio": background}
                    actual = encode(row)
            info.update(clean_audio=clean, background_audio=background)
            for_output.append((grade, actual, encode(info), background is not None, info["shortened"]))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"{grade} 第 {pos} 行，全量第 {number} 行，{exc}") from exc
    return for_output


def prepare_jobs(abc, original, shortened, matches, changed, total, counts):
    """index.tsv 按已发布的行号排列，原清单物理行号还要计入被 publish 跳过的空行。"""
    with ExitStack() as stack:
        src = stack.enter_context(original.open("rb"))
        updates = stack.enter_context(shortened.open("rb"))
        index = stack.enter_context((abc / "index.tsv").open("r", encoding="utf-8-sig"))
        readers = {g: stack.enter_context((abc / f"{g}.jsonl").open("rb")) for g in GRADES}
        if index.readline().rstrip("\r\n") != "line\tgrade\tgrade_line\treasons":
            raise ValueError("index.tsv 表头与 classify_timestamps_abc.py 不符")
        batch, size, line = [], 0, 0
        for number, raw in enumerate(src, 1):
            if number == 1:
                raw = raw.removeprefix(b"\xef\xbb\xbf")
            if not raw.strip():
                continue
            line += 1
            fields = index.readline().split("\t", 3)
            if len(fields) != 4 or fields[0] != str(line) or fields[1] not in ("A", "B", "C"):
                raise ValueError(f"index.tsv 缺行或错序，预期混音清单第 {line} 行")
            grade = fields[1]
            counts[grade] += 1
            pos = counts[grade]
            if fields[2] != str(pos):
                raise ValueError(f"index.tsv 组内行号错误，预期 {grade} 第 {pos} 行")
            if grade == "A":
                continue
            actual = readers[grade].readline()
            if not actual:
                raise ValueError(f"{grade}.jsonl 缺少第 {pos} 行")
            entry = matches.get(number)
            if entry:
                updates.seek(entry.offset)
                raw = updates.readline().removeprefix(b"\xef\xbb\xbf")
            info = dict(grade=grade, grade_line=pos, line=line, original_line=number,
                        shortened=number in changed, shortened_line=entry.line if entry else None)
            batch.append((info, raw, actual))
            size += len(raw) + len(actual)
            if size >= BATCH_BYTES:
                yield batch, str(original.parent)
                batch, size = [], 0
        if line != total or index.readline():
            raise ValueError("全量清单与 index.tsv 总行数不符")
        for grade, reader in readers.items():
            if reader.readline():
                raise ValueError(f"{grade}.jsonl 比 index.tsv 多行")
        if batch:
            yield batch, str(original.parent)


def prepare(args, pool, writers, stage):
    abc, base = args.abc, args.original.absolute()
    short = find_shortened(args.shortened).absolute()
    if base.samefile(short):
        raise ValueError("全量与 shorten 文件不能相同")
    summary = abc / "summary.json"
    if summary.is_file():
        source = json.loads(summary.read_bytes()).get("input")
        if source and Path(source).is_file() and base.samefile(source):
            raise ValueError("输入的是 ABC 分级所用的混音清单，请改用混音前的全量清单")
    files = [base, short, abc / "index.tsv", abc / "B.jsonl", abc / "C.jsonl"]
    versions = [version(p) for p in files]
    print(f"[清单] 使用 {short}，重建混音前的原位匹配", flush=True)
    total, originals = scan(base, False, pool, args.workers, base.parent)
    _, updates = scan(short, True, pool, args.workers, base.parent)
    matches = match_rows(originals, updates)
    # shorten 清单也可能包含完全未裁剪的记录。只将实际替换了音频的行统计为缩短。
    changed = {e.line for e in originals if e.line in matches and e.path != matches[e.line].path}
    print(f"[匹配] 全量 {total:,}，原位匹配 {len(matches):,}，换用 shorten WAV {len(changed):,}", flush=True)
    del originals, updates
    source_counts = Counter()
    stats = {g: Counter(rows=0, unchanged=0, to_original=0, to_shortened=0) for g in GRADES}
    jobs = prepare_jobs(abc, base, short, matches, changed, total, source_counts)
    digest = hashlib.sha256()
    done = 0
    with (stage / MAP).open("wb") as sidecar:
        for batch in ordered(pool, prepare_batch, jobs, args.workers):
            for grade, raw, mapping, mixed, shortened in batch:
                writers[grade].write(raw)
                sidecar.write(mapping)
                digest.update(mapping)
                stats[grade]["rows"] += 1
                key = ("to_shortened" if shortened else "to_original") if mixed else "unchanged"
                stats[grade][key] += 1
                done += 1
                if done % 50000 == 0:
                    print(f"[恢复] 已核对 B/C {done:,} 条", flush=True)
    if any(stats[g]["rows"] != source_counts[g] for g in GRADES):
        raise ValueError("输出 B/C 行数与 index.tsv 不一致")
    if versions != [version(p) for p in files]:
        raise ValueError("运行中输入文件发生了变化")
    return dict(abc=str(abc), original=str(base), shortened=str(short), counts=source_counts,
                results=stats, audio_map_sha256=digest.hexdigest())


def load_mapping(prepared):
    """按分组和重标所用的完整路径索引，重复路径还需用全量原行号区分。"""
    info = json.loads((prepared / "summary.json").read_bytes())
    digest = hashlib.sha256()
    unchanged = Counter()
    mixed = defaultdict(dict)
    with (prepared / MAP).open("rb") as stream:
        for i, raw in enumerate(stream, 1):
            digest.update(raw)
            entry = json.loads(raw)
            key = entry["grade"], entry["clean_audio"]
            if entry["background_audio"] is None:
                unchanged[key] += 1
            else:
                mixed[key][entry["original_line"]] = entry["background_audio"]
            if i % 250000 == 0:
                print(f"[映射] 已读取 {i:,} 条", flush=True)
    if digest.hexdigest() != info["audio_map_sha256"]:
        raise ValueError("audio_map.jsonl 与 prepare 的 summary.json 不匹配")
    ambiguous = {k for k, paths in mixed.items() if len(paths) > 1 or k in unchanged}
    return unchanged, mixed, ambiguous


def restore_batch(grade, first, lines):
    output = []
    for pos, raw in enumerate(lines, first):
        try:
            row = json.loads(raw)
            path = audio(row)
            number = bg = None
            if MARKER in row:
                tag = row.pop(MARKER)
                number, bg = tag["original_line"], tag["background_audio"]
                if type(number) is not int or not isinstance(bg, str):
                    raise ValueError(f"{MARKER} 内容异常")
                mixed_path(row)
                row["audios"] = [bg]
                raw = encode(row)
            output.append((grade, pos, path, number, bg, raw))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"重标结果 {grade} 第 {pos} 行，{exc}") from exc
    return output


def restore_jobs(aligned):
    for grade in GRADES:
        with (aligned / f"{grade}.jsonl").open("rb") as stream:
            first = 1
            while lines := stream.readlines(BATCH_BYTES):
                yield grade, first, lines
                first += len(lines)


def restore(args, pool, writers):
    unchanged, mixed, ambiguous = load_mapping(args.prepared)
    stats = {g: Counter(rows=0, restored=0, from_map=0) for g in GRADES}
    done = 0
    for batch in ordered(pool, restore_batch, restore_jobs(args.aligned), args.workers):
        for grade, pos, path, number, bg, raw in batch:
            key = grade, path
            group = mixed.get(key)
            where = f"重标结果 {grade} 第 {pos} 行"
            if number is not None:
                if not group or group.pop(number, None) != bg:
                    raise ValueError(f"{where} 的重标路径或 {MARKER} 与备份不符，或数据重复")
            elif unchanged[key]:
                unchanged[key] -= 1
            elif group and key not in ambiguous:
                # 有些重标工具会删掉附加字段。只对原先就唯一的完整路径使用备用映射。
                _, bg = group.popitem()
                row = json.loads(raw)
                mixed_path(row)
                row["audios"] = [bg]
                raw = encode(row)
                stats[grade]["from_map"] += 1
            elif key in ambiguous:
                raise ValueError(f"{where} 路径不唯一，重标时必须保留 {MARKER}，无法安全换回")
            else:
                raise ValueError(f"{where} 找不到对应录音或记录重复，音频 {path}")
            writers[grade].write(raw)
            stats[grade]["rows"] += 1
            stats[grade]["restored"] += int(bg is not None)
            done += 1
            if done % 50000 == 0:
                print(f"[换回] 已核对 B/C {done:,} 条", flush=True)
    missing = sum(unchanged.values()) + sum(len(group) for group in mixed.values())
    if missing:
        raise ValueError(f"重标目录中缺少 {missing:,} 条录音，请提供完整 B、C")
    return dict(prepared=str(args.prepared), aligned=str(args.aligned), results=stats)


def run(args):
    out = args.output.absolute()
    if out.exists() or out.is_symlink():
        raise ValueError(f"请指定新输出目录，已有 {out}")
    if args.workers < 1:
        raise ValueError("--workers 必须大于 0")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[开始] {args.command}，{args.workers} 个 CPU 进程，不读取 WAV", flush=True)
    with TemporaryDirectory(dir=out.parent, prefix=".bc_audio_") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        with ExitStack() as stack:
            pool = stack.enter_context(ProcessPoolExecutor(args.workers)) if args.workers > 1 else None
            writers = {g: stack.enter_context((stage / f"{g}.jsonl").open("wb")) for g in GRADES}
            if args.command == "prepare":
                result = prepare(args, pool, writers, stage)
            else:
                result = restore(args, pool, writers)
        result.update(command=args.command, workers=args.workers)
        (stage / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        if out.exists():
            raise ValueError(f"输出目录已存在 {out}")
        stage.rename(out)
    for g, counts in result["results"].items():
        print(f"[{g}] {dict(counts)}")
    print(f"[完成] {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="换成混音前路径，保存映射")
    prep.add_argument("abc", type=Path, help="含 index.tsv、B.jsonl、C.jsonl 的 ABC 目录")
    prep.add_argument("original", type=Path, help="混音用的全量 timestamped.jsonl")
    prep.add_argument("shortened", type=Path, help="混音用的 shorten 文件，或只含一份 *.shortened.jsonl 的目录")
    back = commands.add_parser("restore", help="将新标注配回原混音路径")
    back.add_argument("prepared", type=Path, help="prepare 输出目录")
    back.add_argument("aligned", type=Path, help="含重标后 B.jsonl、C.jsonl 的目录")
    for cmd in (prep, back):
        cmd.add_argument("output", type=Path, help="新建的输出目录")
        cmd.add_argument("--workers", type=int, default=32, help="CPU 进程数，默认 32")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
