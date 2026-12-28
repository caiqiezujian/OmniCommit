#!/usr/bin/env python3
"""只读估算 B/C resegment.py infer 剩余时间。可单独复制到服务器，用 Python 3 运行。

python3 -u resegment_eta.py /path/to/bc_resegment_work_v3 --initial-rate 18.54

适用于普通推理和 recover 后续跑。主动 --retry-failed 重跑最终复核时，
已完成断点没有记录哪些行将再次提交，不能用此脚本估算该轮重跑。
"""
import argparse
from collections import deque
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time


def signature(record):
    # Same serialization as bc_realign.run.dump, without importing the pipeline.
    data = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256((data + "\n").encode()).hexdigest()


def stamp(stat):
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


class Progress:
    def __init__(self, work):
        self.answers = work / "answers"
        info = json.loads((work / "manifest.json").read_bytes())
        config = json.loads((work / "inference.json").read_bytes())
        self.parts, self.jobs = info["parts"], info["jobs"]
        if (signature(info) != config["manifest"] or info["version"] != 1
                or sum(p["count"] for p in self.parts) != self.jobs + info["invalid"]
                or not self.answers.is_dir()):
            raise ValueError("请核对工作目录中的推理配置、清单和 answers/ 目录")
        self.signature = signature(config)
        # Before recover was added, source errors lacked the source_error flag.
        self.legacy = "resegment_response.py" not in config["code"] and info["invalid"] > 0
        self.cache = {}

    def read(self, part):
        path = self.answers / part["name"]
        try:
            key = stamp(path.stat())
        except FileNotFoundError:
            if path.name in self.cache:
                raise ValueError(f"已统计的断点消失了，请检查工作目录 {path}")
            return 0, 0, 0, 0
        old = self.cache.get(path.name)
        if old and old[0] == key:
            return old[1]
        # A retry atomically replaces the file. Cache the identity we actually read.
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            header = json.loads(f.readline())
            body = f.read()
        if (header != dict(signature=self.signature, source=part["digest"],
                           digest=sha256(body).hexdigest()) or body.count(b"\n") != part["count"]):
            raise ValueError(f"断点校验失败 {path}")
        passed = review = pending = 0
        source = None
        for i, raw in enumerate(body.splitlines()):
            row = json.loads(raw)
            if row.get("source_error"):
                continue
            if self.legacy and not row["attempts"] and "error" in row:
                if source is None:
                    data = (self.answers.parent / "inputs" / part["name"]).read_bytes()
                    if sha256(data).hexdigest() != part["digest"]:
                        raise ValueError(f"输入分片校验失败 {part['name']}")
                    source = data.splitlines()
                if "job" not in json.loads(source[i]):
                    continue
            if row.get("pending"):
                pending += 1
            elif "cuts" in row:
                passed += 1
            elif "error" in row:
                review += 1
            else:
                raise ValueError(f"无法识别的断点行 {path}")
        counts = passed, review, pending, stat.st_mtime
        self.cache[path.name] = stamp(stat), counts
        return counts

    def snapshot(self):
        passed = review = pending = latest = 0
        for part in self.parts:
            ok, failed, waiting, modified = self.read(part)
            passed += ok
            review += failed
            pending += waiting
            latest = max(latest, modified)
        if passed + review + pending > self.jobs:
            raise ValueError("断点有效行数超过清单中的 jobs")
        return passed, review, pending, latest


def estimate(samples, now, done, initial):
    # Count changes since monitoring started. A shard's mtime can reflect a
    # retry of just a few rows, so never credit its entire size to that time.
    if samples and done < samples[-1][1]:
        raise ValueError("完成数回退，请核对是否在重新推理已复核行")
    samples.append((now, done))
    while len(samples) > 1 and samples[1][0] <= now - 1800:
        samples.popleft()
    elapsed = now - samples[0][0]
    if elapsed < 600:
        return initial, "参考速度"
    return (done - samples[0][1]) / elapsed, f"近 {elapsed / 60:.0f} 分钟"


def monitor(work, initial, interval):
    tracker = Progress(work)
    samples = deque()
    print(f"[只读] {work}，仅估算 infer，分母为有效输入 {tracker.jobs:,} 行", flush=True)
    while True:
        passed, review, pending, latest = tracker.snapshot()
        done = passed + review
        left = tracker.jobs - done
        rate, label = estimate(samples, time.monotonic(), done, initial)
        now = datetime.now().astimezone()
        line = (f"[{now:%m-%d %H:%M:%S %z}] 已结算 {done:,}/{tracker.jobs:,} "
                f"({done / tracker.jobs if tracker.jobs else 1:.2%})，通过 {passed:,}，"
                f"最终复核 {review:,}，剩余 {left:,}（含待推理断点 {pending:,}）")
        if not left:
            print(line + "。有效行已全部结算，请以推理进程结束为准。", flush=True)
            return
        if latest and time.time() - latest >= 900:
            eta = "超过 15 分钟没有断点更新，暂停估时，请核对目录和推理进程"
        elif rate:
            seconds = left / rate
            end = datetime.fromtimestamp(now.timestamp() + seconds).astimezone()
            eta = (f"{label} {rate:.2f} 行/s，约剩 {seconds/3600:.2f} 小时，"
                   f"预计 {end:%Y-%m-%d %H:%M %z} 结束")
        elif len(samples) > 1 and samples[-1][0] - samples[0][0] >= 600:
            eta = "采样期间尚无新增结算行，继续观察"
        else:
            eta = "等待至少 10 分钟的有效增量，可用 --initial-rate 提供参考行速"
        print(line + "，" + eta, flush=True)
        if not interval:
            return
        time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path, help="当前 infer 命令使用的工作目录")
    p.add_argument("--initial-rate", type=float, help="前 10 分钟使用的全卡每秒新增通过和最终复核行数")
    p.add_argument("--interval", type=int, default=60, help="刷新间隔秒数，默认 60，填 0 只看一次")
    args = p.parse_args()
    if args.interval < 0 or (args.initial_rate is not None and
                             (not math.isfinite(args.initial_rate) or args.initial_rate <= 0)):
        p.error("刷新间隔不能为负，初始速度必须为正数")
    try:
        monitor(args.work.resolve(), args.initial_rate, args.interval)
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        p.error(str(exc))
    except KeyboardInterrupt:
        print("\n已退出监控。")


if __name__ == "__main__":
    main()
