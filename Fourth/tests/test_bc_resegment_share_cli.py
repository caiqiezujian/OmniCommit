"""Exercise both hosts, including a standalone copied bundle and the original finish step."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))
from bc_realign import resegment as pipe


FAKE_VLLM = '''
import json, os, time
from pathlib import Path
from types import SimpleNamespace as Obj
SamplingParams = Obj

class LLM:
    def __init__(self, **kw):
        assert kw["tensor_parallel_size"] == 2
        root = Path(os.environ["TEST_GENERATIONS"])
        group = os.environ["CUDA_VISIBLE_DEVICES"]
        assert group in ("0,1", "2,3")
        self.log = root / (group + ".jsonl")
        self.log.touch()
        if root.name == "remote":
            # Force both workers to take a task even on very fast test machines.
            deadline = time.monotonic() + 20
            while not all((root / name).is_file() for name in ("0,1.jsonl", "2,3.jsonl")):
                assert time.monotonic() < deadline, "expected two independent TP-2 groups"
                time.sleep(0.05)
    def get_tokenizer(self):
        return self
    def encode(self, s, **kw):
        return list(s.encode())
    def apply_chat_template(self, chat, **kw):
        return self.encode(chat[-1]["content"])
    def generate(self, prompts, **kw):
        texts = [json.loads(bytes(p["prompt_token_ids"]))["blocks"][0] for p in prompts]
        with self.log.open("a", encoding="utf-8") as stream:
            for text in texts:
                print(json.dumps(text), file=stream)
        return [Obj(outputs=[Obj(text=json.dumps([[t]]), finish_reason="stop")]) for t in texts]
'''


def test_live_export_standalone_four_gpus_then_resume_and_finish(tmp_path, monkeypatch):
    helper_script = Path(pipe.__file__).with_name("resegment_share.py")
    master, merged = tmp_path / "master", tmp_path / "merged.jsonl"
    bundle, remote = tmp_path / "export", tmp_path / "other host" / "bundle"
    returned = tmp_path / "returned"
    fake, logs = tmp_path / "fake", tmp_path / "calls"
    fake.mkdir()
    (fake / "vllm.py").write_text(FAKE_VLLM, encoding="utf-8")
    for host in ("local", "remote"):
        (logs / host).mkdir(parents=True)

    def run(script, *args, host="local", fails=False):
        proc = subprocess.run(
            [sys.executable, "-B", "-S", "-X", "utf8", str(script), *map(str, args)],
            cwd=remote.parent if host == "remote" else tmp_path, timeout=90,
            capture_output=True, encoding="utf-8",
            env=dict(os.environ, PYTHONPATH=str(fake), TEST_GENERATIONS=str(logs / host)),
        )
        assert bool(proc.returncode) == fails, proc.stdout + proc.stderr

    def calls(host):
        return sorted(json.loads(raw) for file in (logs / host).glob("*.jsonl")
                      for raw in file.read_bytes().splitlines())

    def snapshot():
        return {p.relative_to(master): p.read_bytes() for p in master.rglob("*")
                if p.is_file() and p.name != ".lock"}

    def model(folder, timestamp):
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")
        (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"same test weights")
        for path in folder.iterdir():
            os.utime(path, (timestamp, timestamp))
        return folder

    local_model = model(tmp_path / "model", 1000000000)
    remote_model = model(remote.parent / "different model path", 1200000000)
    texts = [f"第{i}条记录。" for i in range(1, 27)]
    merged.write_bytes(b"".join(pipe.dump(dict(audios=["/clean.wav"], messages=[
        dict(role="assistant", content="<zh><spk1>" + t)])) for t in texts))
    monkeypatch.setattr(pipe, "PART_SIZE", 2)
    info = pipe.prepare(merged, master, workers=1)
    cfg = dict(manifest=pipe.sha(pipe.dump(info)), code=pipe.code_id(),
               model=pipe.fingerprint(local_model / "config.json"),
               weights=[pipe.fingerprint(local_model / "model.safetensors")],
               tp=2, max_model_len=8192, retries=1)
    (master / "inference.json").write_bytes(pipe.dump(cfg))
    (master / "answers").mkdir()
    sig = pipe.sha(pipe.dump(cfg))
    pipe.write_result(master, info["parts"][0], sig, [
        dict(cuts=[[len(t)]], attempts=1) for t in texts[:2]])
    before = snapshot()
    with pipe.exclusive(master):
        run(helper_script, "export", master, bundle)
        assert snapshot() == before
        bundle.rename(remote)
        sub = pipe.manifest(remote)
        assert [p["digest"] for p in sub["parts"]] == [p["digest"] for p in info["parts"][-4:][::-1]]
        for p in sub["parts"]:
            pipe.read_part(remote, p)
        run(remote / "run_4gpu.py", "--model", remote_model, host="remote")
        assert pipe.load(remote / "inference.json")["retries"] == 1
        assert all((logs / "remote" / f"{g}.jsonl").stat().st_size for g in ("0,1", "2,3"))
        assert calls("remote") == sorted(texts[-8:])
        remote.rename(returned)
        run(helper_script, "status", master, returned)
        assert snapshot() == before
        run(helper_script, "merge", master, returned, fails=True)
        assert snapshot() == before

    run(helper_script, "merge", master, returned)
    for p in info["parts"][-4:]:
        assert all("cuts" in row for row in pipe.read_result(master, p, sig))
    run(pipe.__file__, "infer", master, "--gpus", "0,1")
    assert calls("local") == sorted(texts[2:-8])
    out = tmp_path / "final"
    run(pipe.__file__, "finish", merged, master, out, "--workers", "1")
    published = list(map(json.loads, (out / "segmented.jsonl").read_bytes().splitlines()))
    assert [row["merged_line"] for row in published] == list(range(1, 27))
    assert [row["text"] for row in published] == texts
    assert (out / "failed.jsonl").read_bytes() == b""
