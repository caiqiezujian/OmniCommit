"""Bash entry point, real CPU stages and synthetic model calls. No weights required."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bc_flow import FOURTH, cut_before_alignment, flow, read
from bc_realign import run
from bc_realign.batching import BatchLimits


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

    for name in ("ASR_BATCH_SIZE", "ALIGN_BATCH_SIZE", "BATCH_SIZE", "AUDIO_BUDGET_SECONDS",
                 "BATCH_BUFFER", "PREFETCH_WORKERS", "INCLUDE_A"):
        env.pop(name, None)

    def invoke(*extra, ok=True, settings=None):
        command = [bash, (FOURTH / "bc_realign/run_timestamp_day.sh").as_posix(),
                   "--data-dir", tmp_path.as_posix(), "--prepared", (tmp_path / "prepared").as_posix(),
                   "--abc", (tmp_path / "abc").as_posix(), "--multilingual-global", "reference", *extra]
        proc = subprocess.run(command, cwd=tmp_path, env={**env, **(settings or {})}, stdout=subprocess.PIPE, timeout=120,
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
    first = launch()
    assert "bc_realign/resegment.py finish" in first
    assert "--asr-batch-size 64 --align-batch-size 128 --audio-budget-seconds 1920" in first
    assert "--batch-buffer 2 --prefetch-workers 4" in first
    assert "[声学配置] 每卡 ASR ≤64，Aligner ≤128" in first
    assert "全卡源音频" in first and "[性能 GPU cpu] ASR 成功" in first and "Aligner 成功" in first
    plan, = read(tmp_path / "bc_align_work_v4/plan.json")
    assert plan["multilingual_global"] == "reference"
    output = tmp_path / "bc_screened_v4"
    assert read(output / "pending.jsonl") == [flow.bad]
    assert read(output / "structural_only.jsonl") == [flow.keep]
    assert read(output / "timestamped.jsonl")[0]["audios"] == flow.long["audios"]
    resumed = launch("--batch-size", "13")
    assert "--asr-batch-size 13 --align-batch-size 13" in resumed
    custom = launch("--align-batch-size", "17", "--audio-budget-seconds", "600",
                    settings=dict(BATCH_SIZE="8", ASR_BATCH_SIZE="9", ALIGN_BATCH_SIZE="12",
                                  AUDIO_BUDGET_SECONDS="960", PREFETCH_WORKERS="0"))
    assert "--asr-batch-size 9 --align-batch-size 17 --audio-budget-seconds 600" in custom
    assert "--prefetch-workers 0" in custom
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
    options = ["--include-a", "--workers", "2", "--screened", screened.as_posix(),
               "--multilingual-global", "skip", "--asr-batch-size", "12"]
    manual = launch(*options, settings=dict(BATCH_SIZE="24", AUDIO_BUDGET_SECONDS="900"))
    assert "首次复用" in manual
    assert "--asr-batch-size 12 --align-batch-size 24 --audio-budget-seconds 900" in manual
    plan, = read(tmp_path / "bc_align_work_v4/plan.json")
    assert plan["multilingual_global"] == "skip"
    assert read(screened / "timestamped.jsonl")[-1] == flow.keep
    merged = tmp_path / "bc_partition_text_v2/merged.jsonl"
    merged.write_bytes(merged.read_bytes() + b"\n")
    launch(*options, ok=False)


def test_reject_partial_before_inference(flow, launch, tmp_path):
    setup_inputs(flow, tmp_path, limit=1)
    launch(ok=False)
    assert not (tmp_path / "bc_align_work_v4").exists()


@pytest.mark.parametrize("extra, expected", [
    ([], (64, 128, 1920)),
    (["--batch-size", "11"], (11, 11, 1920)),
    (["--align-batch-size", "47", "--batch-size", "12", "--audio-budget-seconds", "960"], (12, 47, 960)),
    (["--batch-size", "18", "--asr-batch-size", "8"], (8, 18, 1920)),
])
def test_direct_align_cli_batch_sizes(tmp_path, monkeypatch, extra, expected):
    """Also cover callers of run.py align without the wrapper."""
    calls = []
    monkeypatch.setattr(run, "configure", lambda args: {})
    monkeypatch.setattr(run, "launch", lambda args, plan: calls.append(args))
    run.main(["align", "prepared", str(tmp_path), "--asr-model", "asr", "--align-model", "fa", *extra])
    args, = calls
    limits = BatchLimits.from_args(args)
    assert limits == BatchLimits(*expected)
    assert limits.buffer(args.batch_buffer) == max(expected[0] * 2, expected[1])
    assert (args.batch_buffer, args.prefetch_workers, args.multilingual_global) == (2, 4, "reference")


@pytest.mark.parametrize("name", ["--batch-size", "--asr-batch-size", "--align-batch-size", "--audio-budget-seconds"])
def test_positive_batch_values_required_before_restore(launch, name):
    log = launch(name, "0", ok=False)
    assert f"{name}: 必须大于零" in log and "[1/4]" not in log
