"""Self-contained paired fixtures, with non-speech test signals in place of recordings."""
from pathlib import Path
import struct
import sys

import numpy as np
import orjson
import soundfile as sf

from data_studio.sources import sha

PARTS = [
    ("我们今天先来聊一下，", 240, 1760, "zh", "spk1"),
    ("怎么安排下周的行程。", 1930, 3450, "zh", "spk1"),
    ("The morning flight", 3780, 4890, "en", "spk2"),
    (" might work better.", 4910, 6250, "en", "spk2"),
    ("What do you think?", 6510, 7720, "en", "spk2"),
    ("可以啊，", 8180, 8740, "zh", "spk1"),
    ("这样到了以后", 8960, 9850, "zh", "spk1"),
    ("还有时间准备。", 9930, 11220, "zh", "spk1"),
    ("那我们就定早上八点。", 11850, 13650, "zh", "spk3"),
    ("Sounds good.", 13920, 14720, "en", "spk2"),
    (" See you there.", 15060, 16260, "en", "spk2"),
]

# Additional rows exercise short changes of language, long waits and right-to-left text.
EXAMPLES = [
    [("지금부터 시작하겠습니다.", 100, 1720, "ko", "spk1"),
     ("好。", 1840, 2200, "zh", "spk2"), ("화면이 잘 보이세요?", 2310, 3900, "ko", "spk1")],
    [("J’ai pris le train", 200, 1310, "fr", "spk1"),
     (" de huit heures.", 1400, 2820, "fr", "spk1"), ("Did you get there in time?", 3300, 5120, "en", "spk2")],
    [("少しお待ちください。", 20, 1920, "ja", "spk1"), ("好的，没问题。", 1750, 3570, "zh", "spk2")],
    [("我们今天主要讨论一下人工智能技术在未来的发展方向。", 80, 8580, "zh", "spk1"),
     ("先看这张图。", 9500, 11000, "zh", "spk1")],
    [("¿A qué hora empieza", 350, 1730, "es", "spk1"),
     (" la reunión?", 1800, 2910, "es", "spk1"), ("At a quarter past ten.", 4500, 6370, "en", "spk2")],
    [("先把会议纪要发出来吧。", 160, 2970, "zh", "spk1"), ("我来整理。", 3150, 4290, "zh", "spk2")],
    [("أين تقع المحطة؟", 610, 2410, "ar", "spk1"), ("Just across the road.", 2660, 4110, "en", "spk2")],
    [("Wir können morgen", 120, 1340, "de", "spk1"), (" darüber sprechen.", 1620, 3300, "de", "spk1")],
]


def dump(o):
    return orjson.dumps(o, option=orjson.OPT_APPEND_NEWLINE)


def sample_row(path, parts=PARTS):
    stamps = []
    for i, (text, a, b, lang, speaker) in enumerate(parts, 1):
        body = f"<{lang}><{speaker}>" + text
        stamp = dict(start_ms=a, end_ms=b, text_plain=text, language=lang, speaker=speaker, text=body)
        stamps.append(dict(stamp, index=i, spans=[stamp], backend="qwen", source_text=body))
    return dict(audios=[str(path)], timestamps=stamps,
                output=dict(segments=[dict(source_text=t["text"]) for t in stamps]),
                messages=[dict(role="assistant", content="".join(t["text"] for t in stamps))])


def make(root, extra=0):
    from bc_realign.precut import rebuild
    root = Path(root).resolve()
    work = root / "first"
    align = work / "align"
    phrases = root / "elsewhere/phrases"
    prep = root / "prepared"
    offsets = root / "source_index"
    final = root / "final"
    for path in (align, phrases, prep, offsets, final):
        path.mkdir(exist_ok=True, parents=True)
    rand = np.random.default_rng(70)
    audio = np.zeros(16500*16, dtype=np.float32)
    for _, a, b, *_ in PARTS:
        n = (b-a)*16
        window = np.interp(np.linspace(0, n, n), np.linspace(0, n, (b-a)//53),
                           rand.uniform(.05, .88, (b-a)//53))
        audio[a*16:b*16] = rand.normal(0, .095, n) * window
    clean, mixed = root / "cs_000210780.wav", root / "mix_000210780.wav"
    sf.write(clean, audio, 16000)
    sf.write(mixed, audio + rand.normal(0, .012, len(audio)), 16000)
    original = sample_row(clean, [("我们今天先来聊一下，怎么安排下周的行程。", 40, 3500, "zh", "spk1"), *PARTS[2:]])
    original["_bc_audio"] = dict(original_line=614, background_audio=str(mixed))
    original["synthesis"] = dict(sample_rate=16000, total_frames=len(audio), clips=[
        dict(start_frame=0, end_frame=56000, source_start_frame=0, source_end_frame=56000,
             source_rate=16000, language="zh", audio=str(clean))])
    raw = dump(original)
    job = dict(grade="B", grade_line=1, merged_line=3, original_line=614, audio=str(clean),
               source_sha256=sha(raw), units=[dict(text=t, speaker=s, language=l, block=i)
                                              for i, (t, a, b, l, s) in enumerate(PARTS)])
    ev = dict(merged_line=3, source_sha256=sha(dump(job)), issues=[], native_check=dict(valid=True),
              switch_check=dict(outcome="new"), recording_ms=16500, duration_ms=16500,
              runs=[dict(first_unit=1, unit_count=len(PARTS), backend="qwen", mode="clip", origin="qwen_new")],
              words=[[dict(text=t, start_ms=a, end_ms=b)] for t, a, b, *_ in PARTS])
    new = rebuild(original, job, ev)
    new.pop("_bc_audio")
    new["audios"] = [str(mixed)]
    (prep / "B.jsonl").write_bytes(raw)
    (offsets / "B").write_bytes(struct.pack("<Q", 0))
    (phrases / "B.jsonl").write_bytes(dump(job))
    (align / "B-0000.jsonl").write_bytes(dump(ev))
    old = sample_row(clean, [("大家好。", 50, 560, "zh", "spk1"), ("我是小明。", 860, 2100, "zh", "spk1")])
    second = dict(grade="C", grade_line=1, merged_line=9, original_line=900, audio=str(clean),
                  source_sha256=sha(dump(old)), issue="semantic_failed", overlap=True)
    kept = dict(merged_line=9, source_sha256=sha(dump(second)), issues=[], retained_row=True,
                native_check=dict(valid=True), switch_check=dict(outcome="original", reason="semantic_failed"))
    (prep / "C.jsonl").write_bytes(dump(old))
    (offsets / "C").write_bytes(struct.pack("<Q", 0))
    (phrases / "C.jsonl").write_bytes(dump(second))
    (align / "C-0000.jsonl").write_bytes(dump(kept))
    (work / "plan.json").write_bytes(dump(dict(
        prepared=str(prep), audio_root=str(root), phrases=str(phrases), source_index=dict(path=str(offsets)),
        parts=[dict(name=f"{g}-0000", grade=g, start=0, end=(phrases/(g+".jsonl")).stat().st_size)
               for g in "BC"])))
    (phrases / "index.json").write_bytes(dump(dict(rows=2)))
    (final / "summary.json").write_bytes(dump(dict(final=True, identity="test",
                                                  bc_outcomes={"new": 1}, timestamped_rows=2+extra)))
    with (final / "timestamped.jsonl").open("wb") as f:
        f.write(dump(new))
        f.write(dump(old))
        for i in range(extra):
            path = root / f"cs_{210781+i:09d}.wav"
            if not path.exists():
                path.hardlink_to(clean)
            f.write(dump(sample_row(path, EXAMPLES[i % len(EXAMPLES)])))
    (final / "provenance.jsonl").write_bytes(
        dump(dict(pending_line=1)) +
        dump(dict(timestamped_line=1, clean_audio=str(clean), background_audio=str(mixed),
                  merged_line=3, grade="B", grade_line=1, outcome="new", runs=ev["runs"])))
    return root


if __name__ == "__main__":
    make(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
