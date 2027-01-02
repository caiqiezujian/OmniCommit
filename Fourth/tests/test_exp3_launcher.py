"""Exercise the isolated experiment-three CLI without running any GPU code."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_training_launchers import FOURTH, GPU_IDS, find_bash


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "Fourth"
    shutil.copytree(
        FOURTH / "SFT-Scripts", root / "SFT-Scripts", ignore=shutil.ignore_patterns("__pycache__")
    )
    (root / "model").mkdir()
    (root / "train.jsonl").write_text("{}\n", encoding="utf-8")
    cache = root / "train.cache"
    cache.mkdir()
    for name in ("check.jsonl", "state.json", "dataset_info.json"):
        (cache / name).write_text("{}\n", encoding="utf-8")
    info = {"intervention_rows": 0, "swift": "3.12.1", "length_limit": 4096}
    (cache / "fourth_cache.json").write_text(json.dumps(info), encoding="utf-8")
    (cache / "tokens.txt").write_text("<|WAIT|>\n<|DIRECT|>\n<|SPK_CHANGE|>\n", encoding="utf-8")
    mock = root / "mock-bin" / "python3"
    mock.parent.mkdir()
    mock.write_bytes(rb"""#!/usr/bin/env bash
if [[ "$1" == *check_sft.py ]]; then
    printf '%s\n' "$@" > checker.argv
elif [[ "$*" == *torch.distributed.run* ]]; then
    printf '%s\n' "$@" > trainer.argv
    printf '%s\n' "$CUDA_VISIBLE_DEVICES" > trainer.gpus
    echo '{}' > outputs/exp3_verified.json
fi
""")
    mock.chmod(0o755)
    return root


def launch(work, mode, *options, dataset="train.cache"):
    return subprocess.run(
        [
            find_bash(),
            "-c",
            'unset CUDA_VISIBLE_DEVICES; export PATH="$PWD/mock-bin:$PATH"; exec bash "$@"',
            "test",
            "SFT-Scripts/train_sft_exp3.sh",
            mode,
            "model",
            dataset,
            "outputs",
            *options,
        ],
        cwd=work,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize("mode", ["pilot", "full"])
def test_cache_recipe(work, mode):
    pilot = mode == "pilot"
    ids = "7,6,5,4,3,2,1,0" if pilot else GPU_IDS
    options = ["--gpu-ids", ids, "--micro-batch-size", "1"] if pilot else []
    cache = work / "train.cache"
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    run = launch(work, mode, *options)
    assert run.returncode == 0, run.stdout + run.stderr
    assert before == {p.name: p.read_bytes() for p in cache.iterdir()}
    assert (work / "trainer.gpus").read_text().strip() == ids
    check = (work / "checker.argv").read_text().splitlines()
    assert check[1].endswith("train.cache/check.jsonl") and "--framework" in check
    assert check[check.index("--cache-manifest") + 1].endswith("train.cache/fourth_cache.json")
    train = (work / "trainer.argv").read_text().splitlines()
    assert "--dataset" not in train
    assert ("--max_epochs" if pilot else "--train_iters") not in train
    flags = {k: v for k, v in zip(train, train[1:]) if k.startswith("--")}
    assert flags["--cached_dataset"].endswith("train.cache")
    assert flags["--new_special_tokens"].endswith("train.cache/tokens.txt")
    assert flags["--external_plugins"].endswith("/omnicommit_exp3_plugin.py")
    expected = {
        "--template": "omnicommit_fourth_qwen3_omni",
        "--train_type": "lora",
        "--lora_rank": "32",
        "--lora_alpha": "128",
        "--target_modules": "all-linear",
        "--freeze_aligner": "true",
        "--freeze_vit": "true",
        "--attention_backend": "flash",
        "--max_length": "4096",
        "--packing_length": "4096",
        "--packing": "true",
        "--padding_free": "true",
        "--split_dataset_ratio": "0",
        "--micro_batch_size": "1" if pilot else "2",
        "--global_batch_size": "64" if pilot else "2992",
        "--save_interval": "3" if pilot else "50",
        ("--train_iters" if pilot else "--max_epochs"): "3" if pilot else "1",
    }
    for key, value in expected.items():
        assert train.count(key) == 1 and flags[key] == value, key
    assert f"global_batch_size={flags['--global_batch_size']}" in run.stdout
    start = train.index("--modules_to_save") + 1
    assert train[start : start + 4] == [
        "word_embeddings",
        "output_layer",
        "thinker.audio_tower.proj1",
        "thinker.audio_tower.proj2",
    ]
    assert start + 4 == len(train) or train[start + 4].startswith("--")


@pytest.mark.parametrize("bad", ["existing", "jsonl", "incomplete", "override", "gpu-count", "micro-batch"])
def test_rejects_unsafe_launch(work, bad):
    if bad == "existing":
        (work / "outputs").mkdir()
    if bad == "incomplete":
        (work / "train.cache" / "state.json").unlink()
    options = {
        "override": ["--lora_rank", "8"],
        "gpu-count": ["--gpu-ids", "0,1,2,3"],
        "micro-batch": ["--micro-batch-size", "3"],
    }.get(bad, [])
    run = launch(work, "full", *options, dataset="train.jsonl" if bad == "jsonl" else "train.cache")
    assert run.returncode != 0
    assert not (work / "trainer.argv").exists()
