"""Recover Qwen phrase boundaries without changing the reference or moving a speaker switch."""
from __future__ import annotations

import json
import re


def _regroup(job, raw):
    """Return a canonical candidate only if whole phrases fit the original blocks in order."""
    # Accept a complete JSON fence, never a JSON substring of an explanation.
    fence = re.fullmatch(r"\s*\x60{3}(?:json)?\s*([\s\S]*?)\s*\x60{3}\s*", raw, re.I)
    try:
        groups = json.loads(fence[1] if fence else raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(groups, list) or not groups:
        return None
    if all(isinstance(s, str) for s in groups):
        groups = [groups]
    if not all(isinstance(g, list) and g for g in groups):
        return None
    phrases = [s for g in groups for s in g]
    if not all(isinstance(s, str) and s.strip() for s in phrases):
        return None

    # Only regroup complete phrases. Do not search ahead for repeated words,
    # split a phrase straddling speakers, or normalize internal spaces.
    blocks = job["blocks"]
    if len(blocks) == 1:
        return [phrases]
    result, index = [], 0
    for block in blocks:
        source = block["text"]
        row, pos = [], 0
        while pos < len(source):
            if source[pos].isspace():
                pos += 1
                continue
            if index == len(phrases):
                return None
            phrase = phrases[index].strip()
            if not source.startswith(phrase, pos):
                return None
            pos += len(phrase)
            row.append(phrase)
            index += 1
        result.append(row)
    return result if index == len(phrases) else None


def checked_cuts(job, raw):
    """Use the same strict validator on the live path and on saved last responses."""
    from bc_realign.resegment_text import validate

    try:
        return validate(job, raw), False
    except ValueError:
        candidate = _regroup(job, raw)
        if candidate is None:
            raise
    return validate(job, json.dumps(candidate, ensure_ascii=False)), True
