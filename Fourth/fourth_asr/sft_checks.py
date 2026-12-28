"""Validate Fourth streaming ASR targets, audio references and optional decoded audio."""
import argparse
import io
import json
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

from .chunk_refs import decode_chunk_ref
from .history_intervention import validate_intervention, validate_v3_totals
from .protocol import DIRECT, EOS, PROTOCOLS, SPK_CHANGE, WAIT, protocol_for_tokens
from .training_prompt import PROMPT_FORMATS, audio_user_prefix
from .training_audio import SAMPLE_RATE, chunk_wav_bytes


def read_tokens(path):
    tokens = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return set(protocol_for_tokens(tokens).tokens)


def _content(message, role):
    if not isinstance(message, dict) or message.get("role") != role:
        raise ValueError(f"Expected a {role} message")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError(f"{role} content must be a string")
    return content


def _check_recast(meta, path, turns):
    if not isinstance(meta, dict) or meta.get("source_audio") != path:
        raise ValueError("recast.source_audio must match the virtual audio references")
    for name, minimum in (("chunk_ms", 1), ("merged_units", 0)):
        if type(meta.get(name)) is not int or meta[name] < minimum:
            raise ValueError(f"Invalid recast.{name}")
    events = meta.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError("recast.events must include an audio_end or annotation_end event")
    previous_turn = 0
    by_kind = {kind: set() for kind in ("speaker_change", "switch_deferred", "punctuation_deferred", "short_deferred",
                                         "audio_end", "annotation_end", "silence_only")}
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Invalid recast.events entry")
        turn, kind = event.get("turn"), event.get("kind")
        if (type(turn) is not int or not 1 <= turn <= turns or turn < previous_turn
                or not isinstance(kind, str) or kind not in by_kind or turn in by_kind[kind]):
            raise ValueError("recast.events requires unique known events in audio turn order")
        previous_turn = turn
        by_kind[kind].add(turn)
    if any(turns in by_kind[k] for k in ("switch_deferred", "punctuation_deferred", "short_deferred")):
        raise ValueError("recast.events cannot defer text beyond the final audio turn")
    for turn in by_kind["short_deferred"]:
        if (turn in by_kind["speaker_change"] or turn in by_kind["switch_deferred"]
                or turn-1 in by_kind["switch_deferred"] or turn-1 in by_kind["short_deferred"]):
            raise ValueError("short_deferred cannot delay a switch or a previously held reply")
    open_end = bool(by_kind["annotation_end"])
    if open_end:
        if by_kind["audio_end"] or by_kind["annotation_end"] != {turns} or events[-1]["kind"] != "annotation_end":
            raise ValueError("annotation_end must be the sole end event and occur last on the final audio turn")
    elif by_kind["audio_end"] != {turns}:
        raise ValueError("recast.events must contain exactly one audio_end on the last audio turn")
    silence_only = bool(by_kind["silence_only"])
    if silence_only and (by_kind["silence_only"] != {1} or len(events) != 2
                         or events[0]["kind"] != "silence_only" or meta["merged_units"] != 0):
        raise ValueError("silence_only requires a first-turn marker, zero merges and a single final end event")
    return open_end, by_kind["speaker_change"], silence_only


def _check_annotation_frames(meta, path, end_seconds, *, decode, allow_header_lookup):
    missing_pair = "source_frames" not in meta and "supervised_frames" not in meta
    source_frames = meta.get("source_frames")
    supervised_frames = meta.get("supervised_frames")
    if decode or (missing_pair and allow_header_lookup):
        import soundfile as sf
        info = sf.info(path)
        end_frame = end_seconds * info.samplerate
        if missing_pair:
            # Some datasets kept the real crop boundaries but omitted both audit fields.
            source_frames, supervised_frames = info.frames, round(end_frame)
        if type(source_frames) is int and source_frames != info.frames:
            raise ValueError("annotation_end source_frames differ from the original audio header")
        if type(supervised_frames) is int and abs(end_frame - supervised_frames) > 1e-5:
            raise ValueError("Last audio reference does not end at supervised_frames of the original audio")
    if (type(source_frames) is not int or type(supervised_frames) is not int
            or not 0 < supervised_frames <= source_frames):
        raise ValueError(f"annotation_end requires integer frame counts with 0 < supervised_frames <= source_frames "
                         f"(supervised_frames={supervised_frames!r}, source_frames={source_frames!r})")


def validate_row(row, token_inventory=None, decode=False, *, allow_header_lookup=False, check_headers=False):
    """Validate one recording from fresh state and return the special tokens it uses."""
    allowed = {"audios", "messages", "recast", "history_intervention"}
    if not isinstance(row, dict) or not {"audios", "messages"} <= row.keys() <= allowed:
        raise ValueError("Expected a Fourth row with audios, messages and optional recast/history_intervention")
    refs, messages = row["audios"], row["messages"]
    if not isinstance(refs, list) or not refs:
        raise ValueError("audios must be a nonempty array of virtual references")
    source_path = decode_chunk_ref(refs[0])["path"]
    if not (PurePosixPath(source_path).is_absolute() or PureWindowsPath(source_path).is_absolute()):
        raise ValueError("Source audio path must be absolute on the training host")
    open_end, expected_switches, silence_only = False, None, False
    if "recast" in row:
        open_end, expected_switches, silence_only = _check_recast(row["recast"], source_path, len(refs))
    expected_pairs = len(refs) if open_end else len(refs) + 1
    if not isinstance(messages, list) or len(messages) != 1 + 2 * expected_pairs:
        raise ValueError("Expected one message pair per audio and an EOS pair only for closed recordings")
    if "history_intervention" in row:
        validate_intervention(row["history_intervention"],
                              [_content(msg, "assistant") for msg in messages[2::2]], len(refs))
    instruction = _content(messages[0], "system")
    profiles = PROTOCOLS.values()
    if token_inventory is not None:
        profiles = [p for p in profiles if set(p.tokens) == set(token_inventory)]
        if not profiles:
            raise ValueError("Unexpected Fourth token inventory")
    profile, _ = PROMPT_FORMATS.get(instruction, (None, None))
    if profile not in profiles:
        raise ValueError("Unexpected Fourth system instruction")
    if not open_end and (_content(messages[-2], "user") != EOS or _content(messages[-1], "assistant") != WAIT):
        raise ValueError("Expected final text-only end_of_audio followed by standalone WAIT")
    if decode or check_headers:
        import soundfile as sf
    if check_headers:
        source_info = sf.info(source_path)
        file_stat = Path(source_path).stat()
        if source_info.samplerate != SAMPLE_RATE:
            from scipy.signal import resample_poly
            if not callable(resample_poly):
                raise ValueError("非 16 kHz 音频需要 scipy.signal.resample_poly")
    tokens = set() if open_end else {WAIT}
    has_text, previous_end = False, 0
    switch_turns = []
    for i, ref in enumerate(refs):
        try:
            segment = decode_chunk_ref(ref)
            if segment["path"] != source_path or abs(segment["start"] - previous_end) > 1e-9:
                raise ValueError("Audio references must cover one recording contiguously from zero")
            samples = round(segment["input_seconds"] * SAMPLE_RATE)
            if samples < max(160, round((segment["end"] - segment["start"]) * SAMPLE_RATE)):
                raise ValueError("Invalid padded Fourth chunk duration")
            if check_headers:
                sr = source_info.samplerate
                if (segment["end"] > source_info.frames / sr + 1e-8
                        or round(segment["start"] * sr) >= round(segment["end"] * sr)):
                    raise ValueError(f"音频分块越界或为空 {source_path}")
                for key, actual in (("audio_size_bytes", file_stat.st_size), ("audio_mtime_ns", file_stat.st_mtime_ns)):
                    if key in segment and segment[key] != actual:
                        raise ValueError(f"原音频已变化，{key} 不匹配 {source_path}")
            previous_end = segment["end"]
            audio_user_prefix(_content(messages[1 + 2*i], "user"), instruction)
            reply = _content(messages[2 + 2*i], "assistant")
            text = profile.parse_reply(reply)
            if silence_only and reply != WAIT:
                raise ValueError("silence_only recordings require standalone WAIT on every audio turn")
            if text:
                if SPK_CHANGE in text:
                    if not has_text and text.lstrip().startswith(SPK_CHANGE):
                        raise ValueError("The initial speaker must not have a change marker")
                    switch_turns.append(i + 1)
                    tokens.add(SPK_CHANGE)
                has_text = True
                if profile.prefix:
                    tokens.add(DIRECT)
            else:
                tokens.add(WAIT)
            if decode:
                with sf.SoundFile(io.BytesIO(chunk_wav_bytes(ref))) as chunk:
                    if (chunk.samplerate != SAMPLE_RATE or chunk.channels != 1
                            or len(chunk) != round(segment["input_seconds"] * SAMPLE_RATE)):
                        raise ValueError("Unexpected decoded audio format or frame count")
        except (ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"audio turn {i+1}: {exc}") from exc
    # A silent excerpt can end on WAIT even when its optional silence marker is absent.
    if open_end and has_text and not reply.startswith(DIRECT):
        raise ValueError(f"audio turn {len(refs)}: annotation_end must end with a DIRECT containing transcript text")
    if expected_switches is not None and expected_switches != set(switch_turns):
        raise ValueError("recast speaker_change events differ from the assistant replies")
    if open_end:
        _check_annotation_frames(row["recast"], source_path, previous_end, decode=decode or check_headers,
                                 allow_header_lookup=allow_header_lookup)
    elif decode or check_headers:
        if not check_headers:
            source_info = sf.info(source_path)
        if round(previous_end * source_info.samplerate) != source_info.frames:
            raise ValueError("Final audio interval ends before or beyond the source recording end")
    if token_inventory is not None and not tokens.issubset(token_inventory):
        raise ValueError(f"Tokens missing from training token file: {sorted(tokens - set(token_inventory))}")
    return tokens


def check_cache_manifest(path, token_path):
    """Do not launch GPU workers with an incomplete or incompatible intervention preflight."""
    from importlib.metadata import version
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("source") and "source_size" in info and Path(info["source"]).is_file():
        state = Path(info["source"]).stat()
        if (info["source_size"], info["source_mtime_ns"]) != (state.st_size, state.st_mtime_ns):
            raise ValueError("构建 Cache 后训练文件大小或修改时间已变化，请核对来源并重新构建 Cache")
    if info.get("format", 0) < 3:
        if info.get("intervention_rows") and "verified_intervention_rows" not in info:
            print("[提醒] 旧缓存没有全量译文校验记录，建议用新版 prepare_packing_cache.py 重新预检。",
                  file=sys.stderr)
        return
    count = info["intervention_rows"]
    if (not 0 < count <= info["rows"] or (info["format"] == 3 and count != info["masked_turns"])
            or count != info.get("verified_intervention_rows")):
        raise ValueError("干预行数、屏蔽轮数和预检行数不一致，请重新构建缓存")
    if info["format"] == 4:
        validate_v3_totals(count, info["masked_turns"], info.get("by_mode"))
    elif info["format"] != 3:
        raise ValueError("不支持此干预缓存版本，请使用对应版本的训练脚本")
    if token_path.read_text(encoding="utf-8-sig").splitlines() != info["tokens"]:
        raise ValueError("缓存协议 token 或顺序已变化，请核对 tokens.txt")
    for package, field in (("ms-swift", "swift"), ("transformers", "transformers"), ("tokenizers", "tokenizers")):
        current = version(package)
        if current != info[field]:
            raise ValueError(f"{package} 缓存环境 {info[field]}、当前训练环境 {current}，"
                             "请使用原环境或在当前环境重新构建缓存")
    print(f"[检查] {count:,} 条干预、{info['masked_turns']:,} 轮已通过译文和恢复轮监督检查", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--tokens-file", type=Path, help="Defaults to DATASET.tokens.txt")
    parser.add_argument("--rows", type=int, help="Check only the first N records (default: entire file)")
    parser.add_argument("--decode", action="store_true", help="Read and validate every audio crop in checked rows")
    parser.add_argument("--framework", action="store_true", help="Verify that ms-swift registers the training template")
    parser.add_argument("--cache-manifest", type=Path, help="Check a prepared Fourth training cache before launch")
    args = parser.parse_args(argv)
    if args.rows is not None and args.rows < 1:
        parser.error("--rows must be a positive integer")
    count = 0
    full_dataset = True
    try:
        token_path = args.tokens_file or Path(str(args.dataset) + ".tokens.txt")
        tokens = read_tokens(token_path)
        if args.cache_manifest:
            check_cache_manifest(args.cache_manifest, token_path)
        with args.dataset.open(encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                if args.rows is not None and count >= args.rows:
                    full_dataset = False
                    break
                try:
                    validate_row(json.loads(line), tokens, args.decode, allow_header_lookup=True)
                except Exception as exc:
                    raise ValueError(f"line {line_no}: {exc}") from exc
                count += 1
        if not count:
            raise ValueError("Dataset contains no records")
        if args.framework:
            from importlib import import_module
            template_name = "omnicommit_fourth_qwen3_omni"
            if template_name not in import_module("omnicommit_fourth_sft_plugin").TEMPLATE_MAPPING:
                raise ValueError(f"Training template was not registered: {template_name}")
    except Exception as exc:
        print(f"[check] {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({"checked_rows": count, "full_dataset_checked": full_dataset,
                      "decoded": args.decode, "framework_checked": args.framework}))
    return 0
