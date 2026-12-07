"""Stream UTF-8 JSONL or a top-level JSON array, with byte offsets for later reads."""
import codecs
import json
import re

_WHITESPACE = b" \t\r\n"
_BLOCK_BYTES = 128 * 1024
# Consume escaped characters as a pair so escaped quotes and backslashes do
# not change string state. Handle a lone backslash at the physical block edge.
_STRUCTURE = re.compile(rb'\\[\s\S]|\\|["{},\[\]]')


def _first_byte(stream):
    stream.seek(0)
    if stream.read(len(codecs.BOM_UTF8)) != codecs.BOM_UTF8:
        stream.seek(0)
    while True:
        offset = stream.tell()
        block = stream.read(_BLOCK_BYTES)
        trimmed = block.lstrip(_WHITESPACE)
        if trimmed or not block:
            return offset + len(block) - len(trimmed), trimmed[:1]


def detect_format(stream):
    """Inspect content rather than the filename; preserve the caller's file position."""
    position = stream.tell()
    try:
        _, first = _first_byte(stream)
        return "array" if first == b"[" else "jsonl"
    finally:
        stream.seek(position)


def _array_items(stream, start, *, allow_empty):
    stream.seek(start)
    record_offset = start
    parts = []
    stack = []
    quoted = escape_next = False
    while True:
        base = stream.tell()
        block = stream.read(_BLOCK_BYTES)
        if not block:
            raise ValueError(f"JSON array has no closing ] before byte {base}")
        chunk_start = 0
        scan_start = 1 if escape_next else 0
        escape_next = False
        for match in _STRUCTURE.finditer(block, scan_start):
            pos = match.start()
            byte = block[pos]
            if byte == ord('"'):
                quoted = not quoted
            elif quoted:
                if byte == ord('\\') and pos + 1 == len(block):
                    escape_next = True
            elif byte == ord('{'):
                stack.append(ord('}'))
            elif byte == ord('['):
                stack.append(ord(']'))
            elif stack and byte in (ord('}'), ord(']')):
                if stack.pop() != byte:
                    raise ValueError(f"Mismatched JSON delimiter at byte {base + pos}")
            elif not stack and byte in (ord(','), ord(']')):
                piece = block[chunk_start:pos]
                if parts:
                    parts.append(piece)
                    piece = b"".join(parts)
                    parts.clear()
                content = piece.lstrip(_WHITESPACE)
                if content:
                    yield record_offset + len(piece) - len(content), content.rstrip(_WHITESPACE)
                elif byte == ord(',') or not allow_empty:
                    raise ValueError(f"Empty JSON array element at byte {base + pos}")
                if byte == ord(']'):
                    remainder = block[pos + 1:]
                    while True:
                        if remainder.strip(_WHITESPACE):
                            raise ValueError("Unexpected data after top-level JSON array")
                        remainder = stream.read(_BLOCK_BYTES)
                        if not remainder:
                            return
                allow_empty = False
                chunk_start = pos + 1
                record_offset = base + chunk_start
        parts.append(block[chunk_start:])


def iter_records(stream, fmt):
    """Yield (byte offset, raw UTF-8 record). A malformed JSONL row can be skipped by the caller."""
    if fmt == "array":
        offset, char = _first_byte(stream)
        if char != b"[":
            raise ValueError("Expected a top-level JSON array")
        yield from _array_items(stream, offset + 1, allow_empty=True)
    elif fmt == "jsonl":
        stream.seek(0)
        offset = 0
        for line in stream:
            start = len(codecs.BOM_UTF8) if not offset and line.startswith(codecs.BOM_UTF8) else 0
            raw = line[start:].lstrip(_WHITESPACE)
            if raw:
                yield offset + len(line) - len(raw), raw.rstrip(_WHITESPACE)
            offset += len(line)
    else:
        raise ValueError(f"Unknown JSON manifest format: {fmt}")


def read_record(stream, offset, fmt):
    """Load one indexed record without scanning the preceding file."""
    position = stream.tell()
    try:
        if fmt == "array":
            _, raw = next(_array_items(stream, offset, allow_empty=False))
        elif fmt == "jsonl":
            stream.seek(offset)
            raw = stream.readline()
        else:
            raise ValueError(f"Unknown JSON manifest format: {fmt}")
        row = json.loads(raw.decode("utf-8"))
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at byte {offset}")
        return row
    finally:
        stream.seek(position)
