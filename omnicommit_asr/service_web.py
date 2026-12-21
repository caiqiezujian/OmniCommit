"""Browser transport for HTTP-compatible meetings or single-pass decoding."""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from urllib.parse import urlparse

import numpy as np

from .http_output_guard import DEFAULT_REPEAT_EARLY_STOP_COUNT
from .http_repetition import DEFAULT_REPETITION_TURNS
from .runtime.media import MediaCursor, MediaStore
from .runtime.streaming import SAMPLE_RATE, chunk_milliseconds
from .service_session import WebStreamSession
from .web_diagnostics import WebDiagnostics
from .web_file_transcription import decode_file_turn


def create_app(backend_factory, options, *, max_sessions=1, auto_reference_factory=None,
               max_window_seconds=None, decode_policy="single_pass", packet_seconds=None,
               max_chunk_ms=8000, web_log_dir=None, save_audio=False, token_logprobs=0, model_path=None,
               max_packet_seconds=8., speaker_delay_enabled=True,
               repetition_turns=DEFAULT_REPETITION_TURNS,
               repeat_early_stop_count=DEFAULT_REPEAT_EARLY_STOP_COUNT):
    if auto_reference_factory is not None:
        raise ValueError("OmniCommit reports speaker changes without identity references")
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    if max_sessions < 1:
        raise ValueError("max_sessions must be positive")
    if max_window_seconds is not None and (not math.isfinite(max_window_seconds)
            or max_window_seconds < options.window_seconds):
        raise ValueError("max_window_seconds must cover the default window")
    if decode_policy not in ("http", "single_pass"):
        raise ValueError("Unknown Web decode policy")
    http_mode = decode_policy == "http"
    default_seconds = options.chunk_seconds
    web_directory = Path(__file__).resolve().parents[1] / "web"
    protocol_settings = {"action_protocol": options.protocol, "decode_policy": decode_policy,
                         "system_prompt": options.meeting_prompt}
    if http_mode:
        from .web_http_session import WebHTTPSession
        if options.context_policy != "window":
            raise ValueError("HTTP mode requires the window context policy")
        if packet_seconds is not None:
            default_seconds = packet_seconds
        if not 1000 <= chunk_milliseconds(default_seconds) <= chunk_milliseconds(max_packet_seconds):
            raise ValueError("HTTP packet size must be between one second and the packet limit")
        if default_seconds > options.window_seconds:
            raise ValueError("Default packet size exceeds the context window")
        # Browser cadence is independent of the model's history budget.
        options = replace(options, chunk_seconds=1.)
        protocol_settings.update(
            decode_unit="whole_packet", max_packet_seconds=max_packet_seconds,
            speaker_delay_enabled=speaker_delay_enabled,
            speaker_delay_packets=int(speaker_delay_enabled),
            speaker_delay_max_packets=2 if speaker_delay_enabled else 0,
            repetition_turns=repetition_turns, repeat_early_stop_count=repeat_early_stop_count,
            gap_recovery=options.enable_recovery and options.protocol in ("speaker", "explicit"),
            recovery_wait_seconds=options.recovery_wait_seconds, recovery_window_seconds=8.,
            recovery_mode="merged_audio")
    else:
        if type(max_chunk_ms) is not int or not chunk_milliseconds(default_seconds) <= max_chunk_ms <= 8000:
            raise ValueError("Invalid Web chunk limit")
        if web_log_dir is not None:
            web_log_dir = Path(web_log_dir).resolve()
            if web_log_dir == web_directory or web_directory in web_log_dir.parents:
                raise ValueError("Web diagnostics must be stored outside the public Web directory")
        if save_audio and web_log_dir is None:
            raise ValueError("Saving audio requires a Web diagnostics directory")
        protocol_settings.update(diagnostic_logging=web_log_dir is not None,
                                 save_audio=save_audio, token_logprobs=token_logprobs)
        if options.context_policy == "window" and default_seconds >= 1:
            protocol_settings.update(min_chunk_ms=1000, max_chunk_ms=max_chunk_ms)
    executor = ThreadPoolExecutor(max_workers=max_sessions if http_mode else 1,
                                  thread_name_prefix="omnicommit-model")
    active = set()
    backend = None
    media_store = MediaStore(max_slots=max(2, max_sessions * 2))

    def window_settings(selected):
        if selected.context_policy != "window":
            return {}
        limit = max_window_seconds
        slots = getattr(backend, "max_audio_turns", None)
        if slots is not None:
            capacity = slots * selected.chunk_seconds
            limit = capacity if limit is None else min(capacity, limit)
        return {"window_seconds": selected.window_seconds, "discard_seconds": selected.discard_seconds,
                "max_window_seconds": limit}

    @asynccontextmanager
    async def lifespan(app):
        nonlocal backend
        async def expire_uploads():
            while True:
                await asyncio.sleep(60)
                media_store.expire()
        expiry_task = None
        try:
            backend = await asyncio.get_running_loop().run_in_executor(executor, backend_factory)
            if "max_chunk_ms" in protocol_settings:
                capacity_ms = round(getattr(backend, "max_audio_seconds", max_chunk_ms / 1000) * 1000)
                if capacity_ms < round(default_seconds * 1000):
                    raise ValueError("Backend cannot decode the configured Web chunk length")
                protocol_settings["max_chunk_ms"] = min(capacity_ms, max_chunk_ms)
            if http_mode:
                protocol_settings.update(
                    scheduling_mode=getattr(backend, "scheduling_mode", "synchronous"),
                    enforce_eager=getattr(backend, "enforce_eager", None),
                    cudagraph_mode=getattr(backend, "cudagraph_mode", None),
                    forced_max_new_tokens=getattr(backend, "forced_max_new_tokens", None),
                    max_batch_size=getattr(backend, "max_batch_size", 1),
                    repeat_early_stop_count=getattr(backend, "repeat_early_stop_count", repeat_early_stop_count))
            expiry_task = asyncio.create_task(expire_uploads())
            yield
        finally:
            if expiry_task is not None:
                expiry_task.cancel()
                await asyncio.gather(expiry_task, return_exceptions=True)
            # In-flight generation finishes before shutdown; no model racing.
            executor.shutdown(wait=True, cancel_futures=True)
            media_store.close()
            if http_mode and hasattr(backend, "close"):
                await asyncio.to_thread(backend.close)

    app = FastAPI(lifespan=lifespan)
    app.state.media_store = media_store
    app.mount("/web", StaticFiles(directory=web_directory), name="web")

    @app.get("/")
    async def index():
        return FileResponse(web_directory / "meeting-v2" / "index.html",
                            headers={"Cache-Control": "no-store"})

    @app.get("/health")
    async def health():
        return JSONResponse({"ready": backend is not None and getattr(backend, "ready", True),
                "protocol": "fourth", "active_sessions": len(active),
                "max_sessions": max_sessions, "chunk_seconds": default_seconds,
                "context_policy": options.context_policy,
                "backend": getattr(backend, "backend_name", type(backend).__name__) if backend else None,
                "max_new_tokens": getattr(backend, "max_new_tokens", None),
                "max_context_tokens": getattr(backend, "max_context_tokens", None),
                "native_prefix_caching": getattr(backend, "enable_prefix_caching", False),
                "native_mm_processor_cache": getattr(backend, "mm_processor_cache_gb", 0) > 0,
                "manual_kv_reuse": False, "file_input": bool(shutil.which("ffmpeg")),
                "automatic_reference": "disabled",
                **window_settings(options), **protocol_settings}, headers={"Cache-Control": "no-store"})

    async def upload_media(request):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            return JSONResponse({"error": "Cross-origin upload denied"}, status_code=403)
        upload = None
        decode_task = None
        try:
            upload = media_store.reserve()
            # Compare runs of the same file without retaining the upload or trusting its name.
            source = hashlib.blake2b(digest_size=16) if not http_mode and web_log_dir is not None else None
            async for chunk in request.stream():
                upload.append(bytes(chunk))
                if source is not None:
                    source.update(chunk)
            if source is not None:
                upload.source_id = source.hexdigest()
            # Do not delete files while a cancelled FFmpeg worker is still using them.
            decode_task = asyncio.create_task(asyncio.to_thread(upload.decode))
            result = await asyncio.shield(decode_task)
            return JSONResponse(result)
        except asyncio.CancelledError:
            if decode_task is not None:
                try:
                    await asyncio.shield(decode_task)
                except Exception:
                    pass
            if upload is not None:
                media_store.discard(upload.media_id)
            raise
        except Exception as exc:
            if upload is not None:
                media_store.discard(upload.media_id)
            return JSONResponse({"error": str(exc)}, status_code=400)

    upload_media.__annotations__["request"] = Request
    app.post("/api/media")(upload_media)

    # Avoid postponed annotation resolving a function-local WebSocket import.
    async def stream(websocket):
        origin = websocket.headers.get("origin")
        if origin and urlparse(origin).netloc != websocket.headers.get("host"):
            await websocket.close(code=1008, reason="Cross-origin connection denied")
            return
        await websocket.accept()
        session = None
        receive_task = None
        cursor = None
        upload = None
        source_heard = None
        attempted_source_end = None
        task = None
        admitted = False
        diagnostics = None
        raw = binary = None
        outcome = "disconnected"

        try:
            init = await asyncio.wait_for(websocket.receive_json(), timeout=10)
            if init.get("type") != "start" or init.get("sample_rate") != 16000:
                raise ValueError("Start requires sample_rate=16000; send mono PCM16 little-endian")
            if len(active) >= max_sessions:
                raise ValueError("Service session capacity reached; no audio accepted")
            source_kind = init.get("source_kind", "microphone")
            if source_kind not in ("microphone", "system", "file"):
                raise ValueError("Unknown audio source")
            include_turn_audio = source_kind == "file" and init.get("include_turn_audio") is True
            range_keys = ("file_start_seconds", "file_end_seconds")
            if source_kind != "file" and any(key in init for key in range_keys):
                raise ValueError("A file range requires an uploaded file session")
            send_seconds = default_seconds
            if "chunk_ms" in init:
                if not http_mode and "max_chunk_ms" not in protocol_settings:
                    raise ValueError("This service uses a fixed chunk length")
                ms = init["chunk_ms"]
                upper_ms = round(max_packet_seconds * 1000) if http_mode else protocol_settings["max_chunk_ms"]
                if type(ms) is not int or not 1000 <= ms <= upper_ms:
                    raise ValueError(f"chunk_ms 须为 1000 至 {upper_ms} 的整数")
                send_seconds = ms / 1000
            window_keys = ("window_seconds", "discard_seconds")
            overrides = {key: init[key] for key in window_keys if key in init}
            if overrides and options.context_policy != "window":
                raise ValueError("Window settings require the window context policy")
            if not http_mode:
                overrides["chunk_seconds"] = send_seconds
            selected = replace(options, **overrides) if overrides else options
            if http_mode and selected.window_seconds < send_seconds:
                raise ValueError("窗口长度不能小于每包时长。")
            plan = init.get("packet_plan_ms", [])
            if "packet_plan_ms" in init:
                if not http_mode or source_kind != "file":
                    raise ValueError("自定义分包只适用于 HTTP 模式下的文件转录。")
                upper_ms = min(round(max_packet_seconds * 1000), int(selected.window_seconds * 1000))
                if not isinstance(plan, list) or len(plan) > 512 or any(
                        type(ms) is not int or not 1000 <= ms <= upper_ms for ms in plan):
                    raise ValueError(f"最多指定 512 包，每包须为 1000 至 {upper_ms} 毫秒的整数。")
            settings = window_settings(selected)
            limit = settings.get("max_window_seconds")
            if limit is not None and selected.window_seconds > limit + 1e-8:
                raise ValueError(f"本服务支持的最大窗口为 {limit:g} 秒。")
            if source_kind == "file":
                upload = media_store.claim(init.get("media_id"))
                cursor = MediaCursor(upload, start_seconds=init.get("file_start_seconds", 0),
                                     end_seconds=init.get("file_end_seconds"), packet_plan_ms=plan)
                source_heard = cursor.start_seconds
            if http_mode:
                session = WebHTTPSession(backend, selected, speaker_delay_enabled=speaker_delay_enabled,
                                         repetition_turns=repetition_turns,
                                         repeat_early_stop_count=repeat_early_stop_count)
            else:
                session = WebStreamSession(backend, selected)
            active.add(session)
            admitted = True
            session_info = {}
            if not http_mode:
                diagnostics = WebDiagnostics(web_log_dir, save_audio, source_kind)
                session.diagnostics = diagnostics
                session_info = await asyncio.to_thread(
                    diagnostics.start, session, model_path, token_logprobs, cursor, init.get("source_file"))
            await websocket.send_json({"type": "ready", "protocol": "fourth",
                "chunk_seconds": send_seconds,
                **({"packet_plan_ms": plan} if plan else {}),
                **({"file_start_seconds": cursor.start_seconds, "file_end_seconds": cursor.end_seconds}
                   if cursor is not None else {}),
                "context_policy": options.context_policy,
                "backend": getattr(backend, "backend_name", type(backend).__name__),
                "warning": {"window": "窗口超长时按整包丢弃旧音频。",
                            "rolling": "Rolling mode is an unverified tail heuristic",
                            "verified": "Verified watermarks required before safe context eviction"}[options.context_policy],
                "automatic_reference": "disabled",
                "auto_reference": "disabled",
                **settings, **protocol_settings, **session_info})
            while True:
                # HTTP meetings and file playback can stay paused until explicit end/disconnect.
                receive = websocket.receive()
                receive_task = asyncio.ensure_future(receive if cursor is not None or http_mode
                                                     else asyncio.wait_for(receive, 120))
                packet = await receive_task
                receive_task = None
                if packet.get("type") == "websocket.disconnect":
                    break
                raw = None  # Set only when file_next actually releases new samples.
                flush_only = False
                binary = packet.get("bytes")
                if binary is not None:
                    if cursor is not None:
                        raise ValueError("File sessions accept only playback-gated server audio")
                    limit_seconds = max_packet_seconds if http_mode else send_seconds
                    if not binary or len(binary) % 2 or len(binary) > round(limit_seconds * SAMPLE_RATE) * 2:
                        raise ValueError("Invalid PCM16 chunk byte length")
                    pcm = np.frombuffer(binary, dtype="<i2").astype(np.float32) / 32768.0
                    call = lambda: session.step(pcm)
                else:
                    event = json.loads(packet.get("text", ""))
                    if "chunk_ms" in event or "packet_plan_ms" in event:
                        raise ValueError("chunk_ms and packet_plan_ms can only be selected at session start")
                    if any(key in event for key in window_keys):
                        raise ValueError("窗口长度和丢弃长度只能在开始转录时设置。")
                    if any(key in event for key in range_keys):
                        raise ValueError("The file range can only be selected when starting a session")
                    if event.get("type") == "end" or (http_mode and event.get("type") == "flush"):
                        flush_only = event["type"] == "flush"
                        if not flush_only and cursor is not None and not cursor.finished:
                            raise ValueError("Drain the played file audio before ending")
                        if not flush_only and cursor is not None and session.turn_count == 0:
                            outcome = "empty"
                            await websocket.send_json({"type": "file_end_empty", "heard_seconds": 0,
                                                       "source_heard_seconds": source_heard})
                            break
                        attempted_source_end = source_heard
                        if cursor is None:
                            call = lambda: session.step(end_of_audio=True)
                    elif event.get("type") == "file_next":
                        if cursor is None:
                            raise ValueError("file_next requires an uploaded file session")
                        # File I/O and scipy resampling should not block other
                        # sockets. Wait for this worker before closing its file.
                        task = asyncio.create_task(asyncio.to_thread(cursor.next_chunk,
                            event.get("release_seconds"), send_seconds,
                            final=event.get("final", False)))
                        raw = await asyncio.shield(task)
                        task = None
                        if raw is None:
                            await websocket.send_json({"type": "file_done" if cursor.finished else "file_wait"})
                            continue
                        attempted_source_end = cursor.position / upload.sample_rate
                    elif event.get("type") == "control":
                        try:
                            op = event.get("op")
                            if op != "commit" or options.context_policy == "window":
                                raise ValueError(f"Unsupported control for fourth: {op}")
                            session.verify_commit(event["through_seconds"], verified=event.get("verified", False))
                            snapshot = {"segments": [], "speakers": [], "aliases": {}, "reference_evidence": {}}
                        except Exception as exc:
                            await websocket.send_json({"type": "control_error", "error": str(exc)})
                        else:
                            await websocket.send_json({"type": "control_ack", "op": event["op"], "snapshot": snapshot})
                        continue
                    else:
                        raise ValueError("Unknown message type")
                if cursor is not None:
                    call = lambda: decode_file_turn(session, cursor, raw, source_heard, attempted_source_end)
                submitted = time.perf_counter()
                def run():
                    begin = time.perf_counter()
                    value = call()
                    value["queue_wait_seconds"] = begin - submitted
                    return value
                task = asyncio.get_running_loop().run_in_executor(executor, run)
                # Cancellation must not free a session while its worker runs.
                result = await asyncio.shield(task)
                task = None
                if flush_only:
                    # Like POST /end with post_end_msg=false: no new turn or EOS.
                    result.update(event="flush", turn=session.turn_count)
                if cursor is not None:
                    source_heard = attempted_source_end
                    attempted_source_end = None
                result["new_segments"] = []
                result["service_seconds"] = time.perf_counter() - submitted
                if diagnostics is not None:
                    await asyncio.to_thread(diagnostics.record, result, raw if cursor is not None else binary)
                if cursor is not None:
                    result["file_complete"] = cursor.finished
                    if include_turn_audio and raw is not None:
                        # MediaCursor's exact 16 kHz PCM16, before the model pads a short final turn.
                        result["audio_pcm16_b64"] = base64.b64encode(raw).decode("ascii")
                if result["event"] == "end_of_audio":
                    outcome = "completed"
                await websocket.send_json(dict(result, type="result"))
                if result["event"] == "end_of_audio":
                    break
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            outcome = "error"
            try:
                failure = {"type": "error", "error": str(exc),
                    "heard_seconds": session.heard_seconds if session else 0,
                    "audio_dropped_silently": False}
                if source_heard is not None:
                    failure["source_heard_seconds"] = source_heard
                    if attempted_source_end is not None:
                        failure.update(source_start_seconds=source_heard, source_end_seconds=attempted_source_end)
                if diagnostics is not None:
                    await asyncio.to_thread(diagnostics.error, failure, raw if cursor is not None else binary, exc)
                await websocket.send_json(failure)
            except Exception:
                pass
        finally:
            if receive_task is not None:
                receive_task.cancel()
                await asyncio.gather(receive_task, return_exceptions=True)
            if task is not None:
                try:
                    await asyncio.shield(task)
                except Exception:
                    pass
            if session:
                session.close()
            if upload is not None:
                media_store.discard(upload.media_id)
            if admitted:
                active.discard(session)
            if diagnostics is not None:
                await asyncio.to_thread(diagnostics.finish, outcome)
            try:
                await websocket.close()
            except Exception:
                pass

    stream.__annotations__["websocket"] = WebSocket
    app.websocket("/stream")(stream)
    return app


def add_web_arguments(parser):
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--max-sessions", type=int, default=1)
    parser.add_argument("--ssl-certfile")
    parser.add_argument("--ssl-keyfile")
    parser.add_argument("--https-host", action="append", default=[], metavar="IP_OR_NAME",
                        help="Issue/reuse a local HTTPS certificate for this browser-facing IP or name (repeatable)")
    parser.add_argument("--cert-dir", type=Path, help="Persist local HTTPS certificates here (default: recipe certs/)")


def serve_web(parser, args, backend_factory, options, app_factory):
    from .web_tls import TLSConfigError, meeting_tls
    try:
        certfile, keyfile = meeting_tls(args, Path(__file__).resolve().parents[1])
    except (OSError, TLSConfigError) as exc:
        parser.error(str(exc))
    import uvicorn
    app = app_factory(backend_factory, options, max_sessions=args.max_sessions)
    max_ms = (round(args.max_packet_seconds * 1000) if getattr(args, "decode_policy", None) == "http"
              else getattr(args, "max_chunk_ms", round(options.chunk_seconds * 1000)))
    uvicorn.run(app, host=args.host, port=args.port, workers=1,
                ws_max_size=max(65536, max_ms * 32),  # mono PCM16 at 16 kHz
                ws_max_queue=4, ssl_certfile=certfile, ssl_keyfile=keyfile)
