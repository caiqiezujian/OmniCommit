"""CPU-only checks for full-clip resegmentation and reversible attribution."""
import json
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from bc_realign import resegment as pipe, resegment_prompt as prompt, resegment_text as text
from bc_realign.resegment_examples import EXAMPLES, MIXED


def recording(*parts):
    return dict(audios=["/clean/shortened.wav"],
                messages=[dict(role="assistant", content="".join(parts))],
                output=json.dumps(dict(segments=[dict(source_text=t) for t in parts])),
                timestamps=[dict(index=i + 1, text=t, start_ms=0, end_ms=0) for i, t in enumerate(parts)])


def job_for(rows, terms=()):
    return dict(blocks=[dict(language=lang, text=t.replace("｜", "")) for lang, t in rows],
                terms=list(terms))


def answer(job, groups):
    return text.validate(job, json.dumps(groups, ensure_ascii=False))


def lines(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def test_same_language_speaker_and_same_speaker_language_changes():
    row = recording("<zh><spk1>从", "<zh><spk1>1小时22分", "<zh><spk1>到", "<zh><spk1>670天，\n",
                    "<zh><spk2>等等！", "<ko><spk2>맞아요.", "<zh><spk1>好。")
    row["_bc_audio"] = dict(original_line=143, background_audio="/bg/mix.wav")
    row["timestamps"][1]["alignment_text"] = "一小时二十二分"
    row["timestamps"][1]["spans"] = [dict(text_plain="1小时"), dict(text_plain="22分")]
    row["timestamps"].reverse()
    before = json.dumps(row)
    job, mapping = text.build(row)
    assert json.dumps(row) == before
    expected = ["从1小时22分到670天，\n", "等等！", "맞아요.", "好。"]
    assert [b["text"] for b in job["blocks"]] == expected
    assert [b["change"] for b in mapping["blocks"]] == [
        [], ["speaker"], ["language"], ["language", "speaker"]]
    chat = prompt.messages(job)
    assert json.loads(chat[-1]["content"]) == dict(blocks=expected, terms=[])
    assert "<spk" not in str(chat) and "/bg" not in str(chat) and "<zh>" not in str(chat)
    result = text.project(job, mapping, answer(job, [
        ["从1小时22分", "到670天，"], ["等等！"], ["맞아요."], ["好。"]]))
    assert [s["speaker"] for s in result["segments"]] == ["spk1", "spk1", "spk2", "spk2", "spk1"]
    assert result["segments"][1]["text"] == "到670天，\n"
    assert result["_bc_audio"] == row["_bc_audio"]
    assert result["source_units"][1] == dict(position=5, index=2, start=1, end=7,
        alignment_text="一小时二十二分", spans=[dict(start=1, end=4), dict(start=4, end=7)])
    assert "".join(s["text"] for s in result["segments"]) == "".join(expected)
    assert all("start_ms" not in s and "end_ms" not in s for s in result["segments"])


def test_inherited_headers_mixed_parent_including_locale_and_hidden_time():
    row = recording("<zh-CN><spk1>好，<zh-TW>明天見。", "<en><spk2>See you.")
    row["messages"][0]["content"] = "[100ms]" + row["messages"][0]["content"]
    row["timestamps"][0].pop("text")  # interval only
    job, mapping = text.build(row)
    assert [b["language"] for b in mapping["blocks"]] == ["zh-CN", "zh-TW", "en"]
    assert mapping["text"] == "好，明天見。See you."
    with pytest.raises(ValueError):
        answer(job, [["好，明天見。"], ["See you."]])
    with pytest.raises(ValueError):
        answer(job, [["好，明天"], ["見。"], ["See you."]])


def test_preserve_repetition_whitespace_and_one_character_attribution():
    row = recording("<en><spk1>Hi! \n", "<spk2> Hi! Hi!  ")
    row["timestamps"][0]["text"] = "Hi!"
    row["timestamps"][1]["text"] = "Hi! Hi!"
    job, mapping = text.build(row)
    result = text.project(job, mapping, answer(job, [["Hi!"], ["Hi!", "Hi!"]]))
    assert result["text"] == "Hi! \n Hi! Hi!  "
    assert [s["text"] for s in result["segments"]] == ["Hi! \n", " Hi!", " Hi!  "]
    assert result["source_units"][0]["end"] == 5
    assert result["source_units"][1]["start"] == 5


def test_child_whitespace_and_two_tts_formats():
    row = recording("<en><spk1>Dear Alex,")
    row["timestamps"][0]["spans"] = [dict(text_plain=x) for x in ("Dear", " ", "Alex,")]
    _, meta = text.build(row)
    assert meta["source_units"][0]["spans"][1] == dict(start=4, end=5)
    for extra in (dict(term="P2", text="测试 P2。"), {"术语": "P2", "句子": "测试 P2。"}):
        job, meta = text.build(dict(audio="a.wav", timestamps=[
            dict(text="测试", start_ms=0, end_ms=900),
            dict(text="P2。", start_ms=900, end_ms=1300)], **extra))
        assert job == dict(blocks=[dict(language="zh", text="测试 P2。")], terms=["P2"])
        assert meta["blocks"][0]["speaker"] == "spk1"


def test_inconsistent_or_missing_attribution_is_never_guessed():
    row = recording("<zh><spk1>原文")
    row["timestamps"][0]["speaker"] = "spk2"
    with pytest.raises(ValueError):
        text.build(row)
    row["timestamps"][0].pop("speaker")
    row["output"] = dict(segments=[dict(source_text="译文")])
    with pytest.raises(ValueError):
        text.build(row)
    row = dict(audio="x.wav", timestamps=[dict(start_ms=0, end_ms=1000, text="Hello!")])
    with pytest.raises(ValueError):
        text.build(row)
    row["timestamps"][0].update(language="en", speaker="spk5")
    assert text.build(row)[1]["blocks"][0]["speaker"] == "spk5"


@pytest.mark.parametrize("code", sorted(EXAMPLES))
def test_all_language_guides_and_examples(code):
    rows = [(code, example) for example in EXAMPLES[code]]
    assert len(set(rows)) >= 10
    job = job_for(rows)
    chat = prompt.messages(job)
    assert prompt.RULES[code] in chat[0]["content"]
    assert prompt.demo(rows)[0] in chat
    assert len(chat) >= 6
    assert text.validate(job, prompt.demo(rows)[1]["content"])
    assert "上次未通过" in prompt.messages(job, retry="切断术语")[0]["content"]
    assert "上次未通过" not in prompt.messages(job)[0]["content"]


@pytest.mark.parametrize("rows", MIXED)
def test_mixed_dialogue_examples(rows):
    job = job_for(rows)
    assert text.validate(job, prompt.demo(rows)[1]["content"])
    chat = prompt.messages(job)
    for question, reply in zip(chat[1:-1:2], chat[2:-1:2]):
        body = json.loads(question["content"])
        assert ["".join(group) for group in json.loads(reply["content"])] == body["blocks"]
    assert prompt.demo(rows)[0] in chat


def test_real_dialogues_match_recording_languages():
    assert set(EXAMPLES) == set(prompt.RULES) == set(prompt.HANDOFF)
    for size in (1, 2, 3):
        for codes in combinations(EXAMPLES, size):
            dialogue = prompt.best_dialogue(codes)
            assert {code for code, _ in dialogue} == set(codes)
            assert text.validate(job_for(dialogue), prompt.demo(dialogue)[1]["content"])
    assert not prompt.best_dialogue(["und"])


def test_no_foreign_examples_for_single_language_or_terms_unless_requested():
    terms = ["星舟K2", "Nova 8 Pro"]
    job = job_for(prompt.TERM_CASE, terms)
    chat = prompt.messages(job)
    question, reply = prompt.demo(prompt.TERM_CASE, terms)
    assert chat[1:3] == [question, reply] and text.validate(job, reply["content"])
    assert question not in prompt.messages(job_for(prompt.TERM_CASE))
    single = prompt.messages(job_for([("zh", "星舟K2调试")], ["星舟K2"]))
    assert "Nova 8 Pro" not in str(single)
    assert json.loads(single[1]["content"])["terms"] == ["星舟K2"]
    assert "星舟K2" not in str(prompt.messages(job_for([("ar", "قاهرة")], ["قاهرة"])))


def test_short_prompt_and_full_language_coverage_even_for_many_switches():
    job = job_for([(lang, EXAMPLES[lang][1]) for lang in EXAMPLES])
    assert len(prompt.SYSTEM) < 400
    assert "WAIT" not in prompt.SYSTEM and "DIRECT" not in prompt.SYSTEM
    for level in ("full", "short", "minimal", "bare"):
        chat = prompt.messages(job, level=level)
        assert all(rule in chat[0]["content"] for rule in prompt.RULES.values())
        assert json.loads(chat[-1]["content"])["blocks"] == [b["text"] for b in job["blocks"]]
        if level == "bare":
            assert len(chat) == 2
            continue
        demos = [s for question in chat[1:-1:2] for s in json.loads(question["content"])["blocks"]]
        assert all(examples[0].replace("｜", "") in demos for examples in EXAMPLES.values())


def test_chemical_units_technical_names_and_model_next_to_quantity():
    src = "澎湃S25次流片"
    with pytest.raises(ValueError):
        answer(job_for([("zh", src)]), [["澎湃S2", "5次流片"]])
    assert answer(job_for([("zh", src)], ["澎湃S2"]), [["澎湃S2", "5次流片"]]) == [[4, 8]]
    job = job_for([("zh", "每100克含有218毫克的嘌呤，")])
    assert answer(job, [["每100克含有", "218毫克的嘌呤，"]])
    assert answer(job_for([("en", "Library file, a .so file,")]), [["Library file,", " a .so file,"]])


@pytest.mark.parametrize("code,phrases", [
    ("en", ["It's a good", " ide", "a."]), ("ru", ["Зап", "рос"]),
    ("ar", ["مُ", "حَمَّد"]), ("es", ["Esa canció", "n es bonita."]),
    ("th", ["เ", "ราจะไป"]), ("zh", ["华为 Mate", " 70 Pro 手机"]),
    ("zh", ["每100", "克含有"]), ("zh", ["从1小时", "22分"]),
    ("zh", ["到670", "天，"]), ("zh", ["这些数据", "，明天发。"]),
    ("en", ["We paid $3.", "14"]), ("zh", ["明天", "。", "可以"]),
    ("zh", ["我", "们", "都", "来", "参加会议"]),
    ("zh", ["我喜欢红色。明天见。"]), ("en", ["We have a very long sentence here with no breaks whatsoever."]),
])
def test_split_rejections(code, phrases):
    with pytest.raises(ValueError):
        answer(job_for([(code, "".join(phrases))], ["Mate 70 Pro"]), [phrases])


def test_no_translation_no_markup_no_rewriting_and_no_malformed_offsets():
    job, meta = text.build(recording("<ko><spk1>얼마예요?"))
    for value in ["多少钱？", ["얼마예요?"], [["多少钱？"]], [["얼마예요？"]], [["얼마예요?", ""]], [[]], []]:
        with pytest.raises(ValueError):
            answer(job, value)
    for value in ([[1]], [[0, 5]], [[True, 5]], [[5, 5]], [[-1, 5]], []):
        with pytest.raises(ValueError):
            text.project(job, meta, value)
    assert answer(job_for([("en", "On Dec. 25,")]), [["On Dec. 25,"]])


def test_length_summary_counts_original_text_separately_by_language():
    samples = [("zh-CN", "明天5点"), ("zh", " 123，"), ("zh", "结束"),
               ("ko", " 다시 한번"), ("ja", "みんな"), ("en", "I’m fine !")]
    sizes = pipe.Counter(pipe.phrase_length(dict(language=c, text=t)) for c, t in samples)
    report = pipe.length_report(sizes)
    assert report["zh"] == dict(unit="汉字", segments=3, p50=2, p90=3,
                                histogram={"0": 1, "2": 1, "3": 1})
    assert report["ko"]["p50"] == report["en"]["p50"] == 2
    assert report["ja"]["p50"] == 3
    assert pipe.length_report({}) == {}


def test_complete_gpu_groups():
    assert pipe.groups("0,1,2,3,4,5,6,7", 2) == ["0,1", "2,3", "4,5", "6,7"]
    for value in ("0,1,2", "0,0", "1,01", "0,,1", "-1,1"):
        with pytest.raises(ValueError):
            pipe.groups(value, 2)


def test_shard_resume_retry_and_damage(tmp_path):
    work = tmp_path / "work"
    merged = tmp_path / "merged.jsonl"
    merged.write_bytes(pipe.dump(recording("<zh><spk1>你好")) + pipe.dump(recording("<zh><spk2>好的")))
    part, = pipe.prepare(merged, work, workers=1)["parts"]
    (work / "answers").mkdir()

    class Model:
        calls = []

        def generate(self, jobs):
            self.calls.append([j["blocks"][0]["text"] for j in jobs])
            return ([dict(cuts=[[2]], attempts=1), dict(error="bad", attempts=3)]
                    if len(self.calls) == 1 else [dict(cuts=[[2]], attempts=1)])

    model = Model()
    assert pipe.infer_part(work, part, "abc", model, False) == (2, 1)
    assert pipe.infer_part(work, part, "abc", model, False) == (0, 1)
    assert pipe.infer_part(work, part, "abc", model, True) == (1, 0)
    assert model.calls == [["你好", "好的"], ["好的"]]
    with pytest.raises(ValueError):
        pipe.read_result(work, part, "stale")
    path = work / "answers" / part["name"]
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        pipe.read_result(work, part, "abc")
    (work / "inputs" / part["name"]).write_bytes(b"bad")
    with pytest.raises(ValueError):
        pipe.read_part(work, part)


def test_index_mismatch_and_atomic_prepare(tmp_path):
    merged = tmp_path / "merged.jsonl"
    merged.write_bytes(pipe.dump(recording("<zh><spk1>好。")))
    (tmp_path / "index.jsonl").write_bytes(pipe.dump(dict(merged_line=2, grade="B", grade_line=1)))
    with pytest.raises(ValueError):
        pipe.prepare(merged, tmp_path / "x", workers=1)
    assert not (tmp_path / "x").exists()


def test_cli_whole_merged_including_no_split_and_failed_rows(tmp_path):
    """Exercise the actual spawn boundary with an offline fake vLLM module."""
    merged, work, out = [tmp_path / name for name in ("merged.jsonl", "work", "result")]
    sample = recording("<zh><spk1>明天", "<zh>几点？", "<ko><spk2>내일요?")
    sample["_bc_audio"] = dict(original_line=100, background_audio="/mix/a.wav")
    rows = [sample, recording("<en><spk1>Hello!"), {"_abc_error": "invalid"}, recording("<ru><spk4>Тест")]
    original = b"".join(map(pipe.dump, rows))
    merged.write_bytes(original)
    index = [dict(merged_line=i + 1, grade=g, grade_line=i//2 + 1, original_line=100 + i, line=99 + i,
                  bucket="no_split" if i == 1 else "need_split")
             for i, g in enumerate("BCBC")]
    (tmp_path / "index.jsonl").write_bytes(b"".join(map(pipe.dump, index)))
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "vllm.py").write_text('''
import os, json
from types import SimpleNamespace as Obj
SamplingParams = Obj
class LLM:
    def __init__(self, **kw):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
        assert kw["tensor_parallel_size"] == 2
    def get_tokenizer(self):
        return self
    def apply_chat_template(self, chat, **kw):
        return list(chat[-1]["content"].encode())
    def encode(self, text, **kw):
        return list(text.encode())
    def generate(self, prompts, **kw):
        results = []
        for p in prompts:
            blocks = json.loads(bytes(p["prompt_token_ids"]))["blocks"]
            reply = [[b] for b in blocks] if blocks[0] != "Тест" else []
            results.append(Obj(outputs=[Obj(text=json.dumps(reply), finish_reason="stop")]))
        return results
''', encoding="utf-8")

    def run(*args, fails=False):
        result = subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", pipe.__file__, *map(str, args)],
                                capture_output=True, encoding="utf-8", timeout=60, cwd=tmp_path,
                                env=dict(os.environ, PYTHONPATH=str(tmp_path)))
        assert (result.returncode != 0) == fails, result.stdout + result.stderr
        return result.stdout

    run("prepare", merged, work, "--workers", 2)
    assert set(pipe.load(work / "prompt_preview.json")) == {"mixed", "single"}
    infer = ("infer", work, "--model", tmp_path, "--gpus", "2,3")
    run(*infer)
    assert "已有完整断点" in run(*infer)
    run(*infer, "--tp", 1, fails=True)
    run("finish", merged, work, out, "--workers", 2)
    results = lines(out / "segmented.jsonl")
    assert [r["ok"] for r in results] == [True, True, False, False]
    assert [r["original_line"] for r in results] == [100, 101, 102, 103]
    assert results[0]["_bc_audio"] == sample["_bc_audio"]
    assert [s["text"] for s in results[0]["segments"]] == ["明天几点？", "내일요?"]
    assert results[2]["stage"] == "source"
    assert results[3]["stage"] == "model" and results[3]["attempts"] == 3
    assert lines(out / "failed.jsonl") == results[2:]
    summary = pipe.load(out / "summary.json")
    assert summary["ok"] == summary["counts"]["prompt_full"] == 2
    assert summary["phrase_lengths"]["zh"]["p50"] == 4
    assert sum(t["segments"] for t in summary["phrase_lengths"].values()) == 3
    assert merged.read_bytes() == original
    merged.write_bytes(original + original)
    run("finish", merged, work, tmp_path / "bad", "--workers", 2, fails=True)
    assert not (tmp_path / "bad").exists()
