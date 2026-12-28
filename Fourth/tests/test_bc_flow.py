"""Exercise B/C preparation, both realignment stages and publication without GPUs."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from bc_realign import acoustic, partition, resegment, resegment_text, run, semantic
from classify_timestamps_abc import run as classify
from fourth_asr.timestamped_source import parse_record
from restore_bc_audio import run as restore_audio


WORDS = ["请把", "最新的", "会议", "记录", "放在", "桌上。"]
TRANSCRIPT = "".join(WORDS)


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def prepare(root, abc, prepared):
    def sample(name, text, duration):
        path = root / f"{name}.wav"
        samples = 0.25 * np.sin(2 * np.pi * 440 * np.arange(duration * 16) / 16000)
        sf.write(path, samples, 16000)
        marked = "<zh><spk1>" + text
        return dict(id=name, audios=[str(path)], duration_ms=duration,
                    messages=[dict(role="assistant", content=marked)],
                    output=dict(segments=[dict(source_text=marked)]),
                    timestamps=[dict(index=1, start_ms=0, end_ms=duration, text_plain=text,
                                     language="zh", speaker="spk1")])

    # Use C,B,A order so that simply concatenating output files fails. Only
    # the clean paths exist, making accidental use of a mixed file observable.
    rows = [sample("mismatch", "明天再开会。", 6000), sample("long", TRANSCRIPT, 4500),
            sample("keep", "好的。", 900)]
    original, short, mixed = root / "original.jsonl", root / "empty.shortened.jsonl", root / "mix.jsonl"
    write(original, rows)
    write(short, [])
    source = [dict(row, audios=[str(root / f"{i:09d}_{'a' * 20}.wav")]) for i, row in enumerate(rows, 1)]
    write(mixed, source)
    classify(SimpleNamespace(input=mixed, output_dir=abc, workers=1))
    for grade, row in zip("CBA", source):
        assert read(abc / f"{grade}.jsonl") == [row]
    restore_audio(SimpleNamespace(command="prepare", abc=abc, original=original, shortened=short,
                                  output=prepared, workers=1))
    return source


@pytest.fixture
def flow(tmp_path, monkeypatch):
    abc, prepared, work, realigned, output, model = (
        tmp_path / name for name in ("abc", "prepared", "work", "realigned", "output", "local_model"))
    bad, long, keep = prepare(tmp_path, abc, prepared)
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    heard = []
    alignment_requests = []

    class Models:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, wavs):
            heard.extend(len(wav) // 16 for wav in wavs)
            return [("Chinese", "鲜花开得正好。" if len(wav) > 5 * 16000 else TRANSCRIPT) for wav in wavs]

        def align(self, batch):
            results = []
            for samples, text, lang in batch:
                alignment_requests.append(text)
                assert lang == "zh" and text.replace(" ", "") == TRANSCRIPT
                assert len(samples) >= 4070 * 16
                results.append([dict(text=word, start_ms=100 + i * 670, end_ms=720 + i * 670)
                                for i, word in enumerate(WORDS)])
            return results

    monkeypatch.setattr(acoustic, "Models", Models)
    # CPU workers run in this process. Restore offline/thread settings after each test.
    with patch.dict(os.environ):
        yield SimpleNamespace(
            bad=bad, long=long, keep=keep, heard=heard, prepared=prepared, work=work,
            alignment_requests=alignment_requests,
            realigned=realigned, output=output,
            align=["align", str(prepared), str(work), "--asr-model", str(model), "--align-model", str(model),
                   "--gpus", "cpu", "--shards", "2", "--batch-size", "2"],
            segment=["segment", str(work), "--rules-only", "--gpus", "cpu"],
            finish=["finish", str(work), str(realigned), "--workers", "1"],
            publish=["publish", str(abc), str(prepared), str(realigned), str(output), "--workers", "1"],
        )


def cut_before_alignment(flow, *, limit=None, fail=False, workers=1):
    parent = flow.prepared.parent
    directory, working, output = parent / "merge", parent / "text_work", parent / "cut"
    partition.run(flow.prepared, directory, workers=1)
    merged = directory / "merged.jsonl"
    info = resegment.prepare(merged, working, workers=1, limit=limit)

    class FakeQwen:
        def generate(self, jobs):
            items = []
            for job in jobs:
                text = job["blocks"][0]["text"]
                if text != TRANSCRIPT and fail:
                    items.append(dict(error="bad model response", attempts=3))
                    continue
                pieces = ["请把最新的", "会议记录", "放在桌上。"] if text == TRANSCRIPT else [text]
                cuts = resegment_text.validate(job, json.dumps([pieces]))
                items.append(dict(cuts=cuts, attempts=1))
            return items

    config = dict(manifest=run.sha(run.dump(info)), code=resegment.code_id())
    run.pin(working / "inference.json", config)
    (working / "answers").mkdir()
    for part in info["parts"]:
        resegment.infer_part(working, part, run.sha(run.dump(config)), FakeQwen(), False)
    resegment.finish(merged, working, output, workers=1)
    flow.align.extend(["--segmented", str(output / "segmented.jsonl"), "--workers", str(workers)])
    return output / "segmented.jsonl"


def test_whole_text_to_timestamps_and_publication(flow):
    cut_before_alignment(flow, workers=2)
    run.main(flow.align)
    assert flow.alignment_requests == ["请把最新的 会议记录 放在桌上。"]
    assert sorted(flow.heard) == [4500, 6000]
    run.main(flow.align)
    assert len(flow.heard) == 2
    with pytest.raises(ValueError, match="二次切分"):
        run.main(flow.segment)
    run.main([*flow.finish[:-1], "2"])
    assert not (flow.work / "segment").exists()
    assert run.load(flow.realigned / "summary.json")["segment"]["mode"] == "precut"
    run.main(flow.publish)
    updated, keep = read(flow.output / "timestamped.jsonl")
    assert keep == flow.keep and updated["audios"] == flow.long["audios"]
    assert updated["messages"] == flow.long["messages"]
    units = parse_record(updated, 4500, release_on="timed-span")
    assert [(u.text, u.start_ms, u.end_ms) for u in units] == [
        ("请把最新的", 100, 1390), ("会议记录", 1440, 2730), ("放在桌上。", 2780, 4070)]
    # Use the real 1 s builder on the clean WAV. The fake mixed path is deliberately absent.
    from recast_1s import recast_record
    clean, = read(flow.realigned / "B.jsonl")
    sft, _, _ = recast_record(clean, flow.prepared, SimpleNamespace(
        tail_policy="keep", continuation_gap_ms=300, number_format="normalized"))
    assert [m["content"] for m in sft["messages"][2:12:2]] == [
        "<|WAIT|>", "<|DIRECT|>请把最新的", "<|DIRECT|>会议记录", "<|WAIT|>", "<|DIRECT|>放在桌上。"]
    assert read(flow.output / "pending.jsonl") == [flow.bad]


def test_failed_cut_is_not_heard_or_published_as_old_timing(flow):
    cut_before_alignment(flow, fail=True)
    run.main(flow.align)
    assert flow.heard == [4500]
    run.main(flow.finish)
    failed, = read(flow.realigned / "review/semantic_failed.jsonl")
    assert failed["merged_line"] == failed["grade_line"] == 1
    run.main(flow.publish)
    assert read(flow.output / "pending.jsonl") == [flow.bad]


def test_screen_uses_existing_precut_evidence_and_preserves_mixed_paths(flow):
    from bc_realign import screen_sft

    cut_before_alignment(flow)
    run.main(flow.align)
    run.main(flow.finish)
    heard = flow.heard.copy()
    screen_sft.main(flow.publish[1:])
    assert flow.heard == heard
    assert read(flow.output / "pending.jsonl") == [flow.bad]
    assert read(flow.output / "structural_only.jsonl") == [flow.keep]
    assert not read(flow.output / "review.jsonl")
    selected, = read(flow.output / "timestamped.jsonl")
    assert selected["audios"] == flow.long["audios"]
    assert selected["timestamps"] == read(flow.realigned / "B.jsonl")[0]["timestamps"]
    assert selected["messages"] == flow.long["messages"]


def test_short_text_trial_never_publishes(flow):
    cut_before_alignment(flow, limit=1)
    run.main(flow.align)
    assert flow.heard == [6000]
    run.main(flow.finish)
    assert run.load(flow.realigned / "summary.json")["partial"]
    with pytest.raises(ValueError, match="不能发布"):
        run.main(flow.publish)


@pytest.mark.parametrize("damage", ["order", "hash", "speaker", "text", "short", "identity", "drop"])
def test_mixed_or_changed_segment_files_fail_before_asr(flow, damage):
    path = cut_before_alignment(flow)
    rows = read(path)
    if damage == "order":
        rows.reverse()
    elif damage == "hash":
        rows[0]["source_sha256"] = "0" * 64
    elif damage == "speaker":
        rows[1]["segments"][0]["speaker"] = "spk9"
    elif damage == "text":
        rows[1]["segments"][0]["text"] = "意外修改"
    elif damage == "short":
        rows.pop()
    elif damage == "identity":
        rows[1]["grade"] = "C"
    else:
        rows[1]["segments"].pop()
    write(path, rows)
    with pytest.raises(ValueError):
        run.main(flow.align)
    assert not flow.heard and not (flow.work / "phrases").exists()


def test_partition_reads_real_abc_prepared_and_align_formats(flow):
    root = flow.prepared.parent
    partition.run(root / "abc", root / "abc_selection", workers=1)
    assert read(root / "abc_selection" / "merged.jsonl") == [flow.bad, flow.long]
    before = partition.run(flow.prepared, root / "before", workers=1)
    assert before["candidate_rows"] == 1 and not flow.heard
    assert read(root / "before" / "no_split.jsonl")[0]["id"] == "mismatch"
    run.main(flow.align)
    after = partition.run(flow.prepared, root / "after", workers=1, work=flow.work)
    assert after["candidate_rows"] == 1 and after["review_only"] == 1
    assert sorted(flow.heard) == [4500, 6000]
    rows = read(root / "after" / "merged.jsonl")
    assert rows == read(root / "before" / "merged.jsonl")
    assert [r["_bc_audio"]["background_audio"] for r in rows] == [
        flow.bad["audios"][0], flow.long["audios"][0]]
    review, target = read(root / "after" / "index.jsonl")
    assert review["issues"] == ["text_mismatch"]
    assert target["targets"][0]["duration_ms"] == 3970


def test_pipeline_splits_reliable_audio_and_withholds_mismatched_text(flow):
    bad, long, keep = flow.bad, flow.long, flow.keep
    realigned, output = flow.realigned, flow.output
    run.main(flow.align)
    assert sorted(flow.heard) == [4500, 6000]
    run.main(flow.segment)
    run.main(flow.finish)
    statuses = read(realigned / "status.jsonl")
    assert [(s["grade"], s["grade_line"], s["ok"]) for s in statuses] == [
        ("B", 1, True), ("C", 1, False)]
    assert statuses[0]["new_grade"] == "A" and statuses[0]["split_units"] == 1
    assert statuses[1]["issues"] == ["text_mismatch"]
    review, = read(realigned / "review" / "text_mismatch.jsonl")
    assert review["reference"] == [bad["messages"][0]["content"]]
    assert review["asr"]["text"] == "鲜花开得正好。"
    aligned, = read(realigned / "B.jsonl")
    clean, = read(flow.prepared / "B.jsonl")
    assert aligned["audios"] == clean["audios"] and aligned["_bc_audio"] == clean["_bc_audio"]
    assert aligned["timestamps"] != clean["timestamps"]

    run.main(flow.publish)
    updated, unchanged = read(output / "timestamped.jsonl")
    pending, = read(output / "pending.jsonl")
    assert unchanged == keep
    assert pending["messages"] == bad["messages"] and pending["timestamps"] == bad["timestamps"]
    for row, original in ((pending, bad), (updated, long)):
        assert row["id"] == original["id"] and row["audios"] == original["audios"]
        assert "_bc_audio" not in row
    assert updated["messages"] == long["messages"] and updated["timestamps"] == aligned["timestamps"]
    units = parse_record(updated, 4500, release_on="timed-span")
    assert len(units) > 1 and all(0 < u.end_ms - u.start_ms <= 3000 for u in units)
    assert (units[0].start_ms, units[-1].end_ms) == (100, 4070)
    assert "".join(u.text for u in units) == TRANSCRIPT
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["published"] == {"A": 1, "B": 1, "C": 0}
    assert summary["pending"] == {"A": 0, "B": 0, "C": 1}


def test_trial_never_publishes_even_when_limit_happens_to_cover_every_row(flow):
    run.main([*flow.align, "--limit", "1"])
    run.main(flow.segment)
    run.main(flow.finish)
    assert json.loads((flow.realigned / "summary.json").read_bytes())["partial"] is True
    assert len(read(flow.realigned / "status.jsonl")) == 2
    with pytest.raises(ValueError, match="不能发布"):
        run.main(flow.publish)
    assert not flow.output.exists()


def test_resume_completed_stages_skips_model_loading_and_rejects_changed_inputs(flow, monkeypatch):
    run.main(flow.align)
    run.main(flow.segment)

    def unexpected(*args, **kwargs):
        pytest.fail("completed shards should be reused without loading models")

    monkeypatch.setattr(acoustic, "Models", unexpected)
    monkeypatch.setattr(semantic, "Segmenter", unexpected)
    run.main(flow.align)
    run.main(flow.segment)
    assert sorted(flow.heard) == [4500, 6000]
    with pytest.raises(ValueError, match="发生变化"):
        run.main([*flow.align, "--similarity", "0.9"])
    with (flow.prepared / "B.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="清单已改变"):
        run.main(flow.finish)
    assert not flow.realigned.exists()


@pytest.mark.parametrize("stage", ["align", "segment"])
def test_resume_discards_only_unfinished_tail_and_checks_source_hash(flow, stage):
    run.main(flow.align)
    if stage == "segment":
        run.main(flow.segment)
    complete, = (flow.work / stage).glob("B-*.jsonl")
    original = complete.read_bytes()
    partial = complete.with_suffix(".partial")
    complete.rename(partial)
    with partial.open("ab") as stream:
        stream.write(b'{"source_sha256":')
    run.main(getattr(flow, stage))
    assert complete.read_bytes() == original and not partial.exists()
    assert sorted(flow.heard) == [4500, 6000]
    complete.rename(partial)
    write(partial, [dict(json.loads(original), source_sha256="0" * 64)])
    with pytest.raises(ValueError, match="断点与输入不一致"):
        run.main(getattr(flow, stage))
    assert not complete.exists()


def test_tampered_status_cannot_promote_a_mismatch(flow):
    run.main(flow.align)
    run.main(flow.segment)
    run.main(flow.finish)
    path = flow.realigned / "status.jsonl"
    original = path.read_bytes()
    assert original.count(b'"ok":false') == 1
    path.write_bytes(original.replace(b'"ok":false', b'"ok":true'))
    with pytest.raises(ValueError, match="status.jsonl"):
        run.main(flow.publish)
    assert not flow.output.exists()


@pytest.mark.parametrize("precut_mode", [False, True])
def test_spawn_device_isolation_and_tp_then_parallel_finish(flow, tmp_path, precut_mode):
    """Use real worker subprocesses with tiny stand-ins for all GPU packages."""
    import subprocess
    fake = tmp_path / "standins"
    fake.mkdir()
    (fake / "torch.py").write_text("""
from types import SimpleNamespace
cuda = SimpleNamespace(set_device=lambda i: None, is_available=lambda: True,
                       is_bf16_supported=lambda: True)
bfloat16 = 'bfloat16'
""", encoding="utf8")
    (fake / "qwen_asr.py").write_text("""
from types import SimpleNamespace as Obj
import os
from pathlib import Path
class Qwen3ASRModel:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        Path(__file__).with_name('worker-' + os.environ['CUDA_VISIBLE_DEVICES']).touch()
        assert kwargs['device_map'] == 'cuda:0'
        return cls()
    def transcribe(self, audio, language):
        return [Obj(language='Chinese',text='请把最新的会议记录放在桌上。' if len(x)==4500*16
                    else '无关文本') for x, _ in audio]
class Qwen3ForcedAligner:
    aligner_processor = Obj()
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()
    def align(self, audio, text, language):
        return [Obj(items=[Obj(text=w, start_time=i*.67+.1, end_time=i*.67+.72)
                for i,w in enumerate('请把 最新的 会议 记录 放在 桌上'.split())]) for _ in audio]
""", encoding="utf8")
    (fake / "vllm.py").write_text("""
from types import SimpleNamespace as Obj
import os
SamplingParams=Obj
class LLM:
    def __init__(self, **kwargs):
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,5'
        assert kwargs['tensor_parallel_size'] == 2
    def get_tokenizer(self):
        return Obj(apply_chat_template=lambda *a,**kw:[1,2])
    def generate(self, prompts, **kwargs):
        return [Obj(outputs=[Obj(text='[3,6]',finish_reason='stop')]) for _ in prompts]
""", encoding="utf8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(fake), os.environ.get("PYTHONPATH", "")]))
    if precut_mode:
        cut_before_alignment(flow, workers=2)
    stage = list(flow.align)
    stage[stage.index("cpu")] = "2,5"
    commands = [stage]
    if not precut_mode:
        commands.append(["segment", flow.work, "--model", stage[stage.index("--asr-model")+1],
                         "--gpus", "2,5", "--tp", "2"])
    commands.append(["finish", flow.work, flow.realigned, "--workers", "2"])
    for command in commands:
        proc = subprocess.run([sys.executable, "-X", "utf8", str(FOURTH / "bc_realign/run.py"),
                               *map(str, command)], env=env, capture_output=True, timeout=90)
        assert proc.returncode == 0, (proc.stdout + proc.stderr).decode(errors="replace")
    assert (fake / "worker-2").exists() and (fake / "worker-5").exists()
    assert [s["ok"] for s in read(flow.realigned / "status.jsonl")] == [True, False]
