#!/usr/bin/env python3
"""OmniCommit Data Studio. Run from anywhere, no model weights or GPU required."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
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
    p.add_argument("--edges", type=Path, help="只读挂载首尾 ASR 核验生成的 edges.sqlite3，默认使用 final")
    a = p.parse_args(argv)
    if not (1 <= a.workers <= 128 and 1 <= a.port <= 65535):
        p.error("请指定 1～128 个进程和有效端口")
    if a.provenance and not a.jsonl:
        p.error("--provenance 需搭配 --jsonl")
    if a.jsonl and a.source != "auto":
        p.error("--jsonl 已选用独立清单，无需同时指定 --source")
    if a.report_dir and not a.audit:
        p.error("--report-dir 需搭配 --audit")
    if (a.audit or a.edges) and not a.jsonl and a.source == "auto":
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
        if a.index_only:
            from data_studio.indexer import Catalog
            if a.edges:
                from data_studio.edge_store import EdgeStore
                EdgeStore(a.edges, sources[default])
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
        app = create_app(sources, default, a.state_dir, a.workers, key, warnings, audit_dir, edges=a.edges)
        if a.edges:
            print(f"[首尾复核] {a.edges.resolve()}", flush=True)
        addr = f"[{a.host}]" if ":" in a.host else a.host
        if a.host in ("0.0.0.0", "::"):
            addr = "服务器IP"
        if os.getenv("STUDIO_TUNNEL") == "1":
            addr = "127.0.0.1"
        print(f"[打开] http://{addr}:{a.port}/" + ("#key=" + quote(key, safe="") if key else ""), flush=True)
        if not local:
            print("[提醒] 请在可信内网使用，勿分享含访问密钥的链接或日志。", flush=True)
        uvicorn.run(app, host=a.host, port=a.port, access_log=False)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
