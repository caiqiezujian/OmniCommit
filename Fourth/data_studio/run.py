#!/usr/bin/env python3
"""OmniCommit Data Studio. Run from anywhere, no model weights or GPU required."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import sqlite3
import sys
from urllib.parse import quote

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_studio.sources import DEFAULT_ROOT, discover


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="bc_parallel_switch 工作目录")
    p.add_argument("--source", choices=("auto", "first", "first_export", "final"), default="auto",
                   help="初次打开的来源，auto 优先首批断点")
    p.add_argument("--jsonl", type=Path, help="独立 timestamped.jsonl，不需要 first 或 final")
    p.add_argument("--provenance", type=Path, help="独立文件可选的来源映射，默认找同级 provenance.jsonl")
    p.add_argument("--audio-root", type=Path, help="清单中相对音频路径的基准目录")
    p.add_argument("--state-dir", type=Path, default=DEFAULT_ROOT.parent / "data_studio_cache",
                   help="索引和复核数据库目录")
    p.add_argument("--workers", type=int, default=32, help="后台索引进程上限，默认 32")
    p.add_argument("--host", default="127.0.0.1", help="默认仅本机或通过 SSH 隧道访问")
    p.add_argument("--port", type=int, default=8877)
    p.add_argument("--index-only", action="store_true", help="只建立所选数据源的可续建索引")
    p.add_argument("--audit", action="store_true", help="扫描语种切换、句号及末尾，读取音频局部能量，默认使用 final")
    p.add_argument("--report-dir", type=Path, help="--audit 的统计报告与逐位置筛选清单输出目录")
    review = p.add_mutually_exclusive_group()
    review.add_argument("--edges", type=Path, help="只读挂载首尾 ASR 核验生成的 edges.sqlite3，默认使用 final")
    review.add_argument("--live-edges", type=Path, help="持续读取 edge_asr 目录中已完整保存的分片")
    review.add_argument("--live-asr", nargs="?", type=Path, metavar="AUDIT_DIR",
                        const=DEFAULT_ROOT.parent / "timestamp_audit",
                        help="同时加载 zero_asr 全量结果和 edge_asr 运行中结果，默认在 datasets/1224/timestamp_audit")
    p.add_argument("--zero-asr", type=Path, help="读取 zero_asr 目录中已汇总的 full/all.jsonl")
    p.add_argument("--triage", nargs="?", type=Path, metavar="AUDIT_DIR",
                   const=DEFAULT_ROOT.parent / "timestamp_audit",
                   help="读取 edge_recheck/report 和 zero_asr/full，打开可用、已过滤、待复核三分类审听页")
    p.add_argument("--export-triage", type=Path, metavar="DIR",
                   help="配合 --triage，将三份时间戳清单写入新目录后退出，不启动网站")
    a = p.parse_args(argv)
    if a.export_triage and (not a.triage or a.index_only or a.audit):
        p.error("--export-triage 需搭配 --triage，不能同时使用 --index-only 或 --audit")
    if not (1 <= a.workers <= 128 and 1 <= a.port <= 65535):
        p.error("请指定 1～128 个进程和有效端口")
    if a.provenance and not a.jsonl:
        p.error("--provenance 需搭配 --jsonl")
    if a.jsonl and a.source != "auto":
        p.error("--jsonl 已选用独立清单，无需同时指定 --source")
    if a.report_dir and not a.audit:
        p.error("--report-dir 需搭配 --audit")
    if a.live_asr:
        if a.zero_asr:
            p.error("--live-asr 已包含 0 ms 复核，路径不同请使用 --zero-asr 和 --live-edges")
        a.zero_asr = a.live_asr / "zero_asr"
        a.live_edges = a.live_asr / "edge_asr"
    if (a.audit or a.edges or a.live_edges or a.zero_asr or a.triage) and not a.jsonl and a.source == "auto":
        a.source = "final"
    if a.audit:
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
    try:
        sources, warnings = discover(a.root, a.jsonl, a.audio_root, a.provenance)
        default = next(iter(sources)) if a.source == "auto" else a.source
        for msg in warnings:
            print("[提醒]", msg, flush=True)
        if default not in sources:
            p.error(f"没有找到 {default} 数据，当前可用 {', '.join(sources)}")
        a.state_dir = a.state_dir.resolve()
        audit_dir = None
        if a.audit:
            audit_dir = a.report_dir or a.state_dir / ("audit-" + default + "-" + sources[default].signature[:20])
            print(f"[审听报告] {audit_dir.resolve()}", flush=True)
        print(f"[数据] {sources[default].path}\n[索引及标记] {a.state_dir}", flush=True)
        if a.export_triage:
            from data_studio.triage import TriageStore
            from data_studio.triage_export import export
            source = sources[default]
            export(source, TriageStore(a.triage, source, a.state_dir), a.export_triage)
            return
        if a.index_only:
            from data_studio.indexer import Catalog
            if a.triage:
                from data_studio.triage import TriageStore
                report = TriageStore(a.triage, sources[default], a.state_dir)
                print("[三分类]", report.status["counts"], flush=True)
            if a.edges:
                from data_studio.edge_store import EdgeStore
                EdgeStore(a.edges, sources[default])
            if a.zero_asr:
                from data_studio.zero_store import ZeroStore
                ZeroStore(a.zero_asr, sources[default], a.state_dir)
            if a.live_edges:
                from data_studio.live_edges import LiveEdgeStore
                live = LiveEdgeStore(a.live_edges, sources[default], a.state_dir)
                try:
                    live.refresh()
                    if live.status["error"]:
                        raise ValueError(live.status["error"])
                    print(f"[首尾复核] 已索引 {live.status['rows']:,} 条")
                finally:
                    live.close()
            catalog = Catalog(sources[default], a.state_dir, a.workers, audit_dir)
            if not catalog.done:
                catalog.build()
            if catalog.error:
                p.error(catalog.error)
            print(f"[完成] {catalog.counts['rows']:,} 条，格式异常 {catalog.counts['invalid']:,} 条")
            return
        import uvicorn
        from data_studio.server import create_app
        local = a.host in ("127.0.0.1", "localhost", "::1")
        key = os.environ.get("STUDIO_KEY") or ("" if local else secrets.token_urlsafe(24))
        if a.edges:
            print(f"[首尾复核] {a.edges.resolve()}", flush=True)
        if a.zero_asr:
            print(f"[0 ms 复核] {a.zero_asr.resolve() / 'full/all.jsonl'}", flush=True)
        if a.live_edges:
            print(f"[首尾复核] 跟踪 {a.live_edges.resolve() / 'blocks'} 中的完整分片", flush=True)
        app = create_app(sources, default, a.state_dir, a.workers, key, warnings, audit_dir,
                         edges=a.edges, live_edges=a.live_edges, zero_asr=a.zero_asr, triage=a.triage)
        addr = f"[{a.host}]" if ":" in a.host else a.host
        if a.host in ("0.0.0.0", "::"):
            addr = "服务器IP"
        if os.getenv("STUDIO_TUNNEL") == "1":
            addr = "127.0.0.1"
        print(f"[打开] http://{addr}:{a.port}/" + ("#key=" + quote(key, safe="") if key else ""), flush=True)
        if not local:
            print("[提醒] 请在可信内网使用，勿分享含访问密钥的链接或日志。", flush=True)
        uvicorn.run(app, host=a.host, port=a.port, access_log=False)
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
