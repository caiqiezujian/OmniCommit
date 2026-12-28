"""Bash entry point, real CPU stages and synthetic model calls. No weights required."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_flow import FOURTH, cut_before_alignment, flow, read


@pytest.fixture
def launch(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt" and shutil.which("git"):
        exe = Path(shutil.which("git")).resolve().parents[1] / "bin/bash.exe"
        bash = str(exe) if exe.is_file() else None
    if not bash:
        pytest.skip("Bash required")
    fake = tmp_path / "models"
    fake.mkdir()
    (fake / "torch.py").write_text("float32 = 'float32'\n", encoding="utf8")
    (fake / "qwen_asr.py").write_text("""
from types import SimpleNamespace as Obj
from pathlib import Path
class Qwen3ASRModel:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        with Path(__file__).with_name('loads').open('a') as stream:
            stream.write('1')
        return cls()
    def transcribe(self, audio, language):
        return [Obj(language='Chinese', text='请把最新的会议记录放在桌上。' if len(x)==4500*16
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
    model = tmp_path / "local_model"
    (model / "ar").mkdir(parents=True)
    (model / "ar/config.json").write_text("{}", encoding="utf8")
    search = [str(fake), *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]
    env = dict(os.environ, PYTHON=Path(sys.executable).as_posix(), PYTHONPATH=os.pathsep.join(search),
               PYTHONUTF8="1", WORKERS="1", GPUS="cpu", ASR_MODEL=model.as_posix(),
               ALIGN_MODEL=model.as_posix(), CTC_MODEL=model.as_posix(), MULTILINGUAL_GLOBAL="skip")

    def invoke(*extra, ok=True):
        command = [bash, (FOURTH / "bc_realign/run_timestamp_day.sh").as_posix(),
                   "--data-dir", tmp_path.as_posix(), "--prepared", (tmp_path / "prepared").as_posix(),
                   "--abc", (tmp_path / "abc").as_posix(), "--multilingual-global", "reference", *extra]
        proc = subprocess.run(command, cwd=tmp_path, env=env, stdout=subprocess.PIPE, timeout=120,
                              stderr=subprocess.STDOUT, encoding="utf8", errors="replace")
        assert (proc.returncode == 0) == ok, proc.stdout
        return proc.stdout
    return invoke


def setup_inputs(flow, root, *, manual=False, limit=None):
    cut_before_alignment(flow, limit=limit)
    (root / "merge").rename(root / "bc_partition_text_v2")
    (root / "text_work").rename(root / ("bc_resegment_work_v2" if manual else "bc_resegment_work_v3"))
    if manual:
        (root / "cut").rename(root / "bc_resegmented_v3")


def test_new_run_resume_and_stale_output(flow, launch, tmp_path):
    setup_inputs(flow, tmp_path)
    (tmp_path / "bc_resegment_work_v2").mkdir()
    assert "bc_realign/resegment.py finish" in launch()
    plan, = read(tmp_path / "bc_align_work_v4/plan.json")
    assert plan["multilingual_global"] == "reference"
    output = tmp_path / "bc_screened_v4"
    assert read(output / "pending.jsonl") == [flow.bad]
    assert read(output / "structural_only.jsonl") == [flow.keep]
    assert read(output / "timestamped.jsonl")[0]["audios"] == flow.long["audios"]
    resumed = launch()
    assert "bc_realign/resegment.py finish" not in resumed
    assert "bc_realign/run.py finish" not in resumed and "bc_realign/screen_sft.py" not in resumed
    assert (tmp_path / "models/loads").read_text() == "1"
    launch("--include-a", ok=False)
    launch("--multilingual-global", "skip", ok=False)
    (output / "timestamped.jsonl").write_bytes(b"")
    launch(ok=False)


def test_manual_finish_v2_and_different_sources(flow, launch, tmp_path):
    setup_inputs(flow, tmp_path, manual=True)
    screened = tmp_path / "clean outputs"
    options = ["--include-a", "--workers", "2", "--screened", screened.as_posix()]
    assert "首次复用" in launch(*options)
    assert read(screened / "timestamped.jsonl")[-1] == flow.keep
    merged = tmp_path / "bc_partition_text_v2/merged.jsonl"
    merged.write_bytes(merged.read_bytes() + b"\n")
    launch(*options, ok=False)


def test_reject_partial_before_inference(flow, launch, tmp_path):
    setup_inputs(flow, tmp_path, limit=1)
    launch(ok=False)
    assert not (tmp_path / "bc_align_work_v4").exists()
