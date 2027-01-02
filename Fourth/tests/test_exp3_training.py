"""Exercise the actual experiment hooks with CPU tensors and an isolated PEFT export."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "SFT-Scripts")]
torch = pytest.importorskip("torch")
safe = pytest.importorskip("safetensors.torch")

import exp3_training as exp

from fourth_asr.protocol import get_protocol


class Tokenizer:
    all_special_tokens = get_protocol("speaker").tokens
    unk_token_id = 0

    def convert_tokens_to_ids(self, token):
        return 5 + self.all_special_tokens.index(token)

    def encode(self, token, add_special_tokens):
        assert not add_special_tokens
        return [self.convert_tokens_to_ids(token)]


def fake_model():
    nn = torch.nn
    visual = nn.Module()
    visual.thinker = nn.Module()
    visual.thinker.visual = nn.Linear(2, 2).requires_grad_(False)
    tower = visual.thinker.audio_tower = nn.Module()
    tower.encoder = nn.Linear(2, 2).requires_grad_(False)
    for proj in ("proj1", "proj2"):
        wrapper = nn.Module()
        wrapper.original_module = nn.Linear(2, 2).requires_grad_(False)
        layer = nn.Linear(2, 2)
        nn.init.eye_(layer.weight)
        nn.init.zeros_(layer.bias)
        wrapper.modules_to_save = nn.ModuleDict({"default": layer})
        setattr(tower, proj, wrapper)
    return SimpleNamespace(visual=visual)


class Bridge:
    def export_weights(self, models, *, is_peft_format):
        self._peft_modules_to_save = {"thinker.lm_head", "thinker.model.embed_tokens"}
        for name, p in models[0].visual.state_dict().items():
            if ".modules_to_save." in name:
                yield exp.PEFT_PREFIX + name.replace(".default.", "."), p


def trainer(tmp_path, *, ignore_scale=False):
    class Trainer:
        def setup_model_and_optimizer(self):
            self.args = SimpleNamespace(save=tmp_path)
            self.template = SimpleNamespace(tokenizer=Tokenizer())
            self.unwrapped_models = [fake_model()]
            self.bridge = Bridge()
            return self.unwrapped_models

        def loss_func(self, output_tensor, *, labels, loss_scale=None, **kwargs):
            if not ignore_scale and loss_scale is not None:
                output_tensor = output_tensor.float() * loss_scale
            valid = labels != -100
            return (output_tensor * valid).sum(), valid.sum(), {}

        def save_checkpoint(self, iteration):
            out = tmp_path / f"checkpoint-{iteration}"
            out.mkdir()
            tensors = dict(self.bridge.export_weights(self.unwrapped_models, is_peft_format=True))
            config = {
                "r": 32,
                "lora_alpha": 128,
                "modules_to_save": sorted(self.bridge._peft_modules_to_save),
            }
            (out / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            safe.save_file(tensors, out / "adapter_model.safetensors")

    exp.install(Trainer, lambda: True)
    exp.install(Trainer, lambda: True)  # repeated registration must not produce 9x
    instance = Trainer()
    instance.setup_model_and_optimizer()
    return instance


def test_packed_targets_and_existing_history_mask(tmp_path):
    run = trainer(tmp_path)
    # Already shifted packed labels. Prompt, WAIT, DIRECT, change, text, change, masked.
    labels = torch.tensor([[-100, 5, 6, 7, 12, 7, -100]])
    tokens = torch.ones_like(labels, dtype=torch.float32, requires_grad=True)
    loss, count, _ = run.loss_func(tokens, labels=labels, packed_seq_params=object())
    assert (loss.item(), count.item()) == (9, 5)
    loss.backward()
    assert tokens.grad.tolist() == [[0, 1, 1, 3, 1, 3, 0]]
    existing = torch.tensor([[1, 1, 0.5, 0, 1, 0.5, 0]])
    scaled = exp.change_scale(labels, 7, existing)
    assert scaled.tolist() == [[1, 1, 0.5, 0, 1, 1.5, 0]]
    assert existing[0, 5] == 0.5
    assert labels.tolist() == [[-100, 5, 6, 7, 12, 7, -100]]


def test_audio_updates_and_reloads(tmp_path):
    run = trainer(tmp_path)
    tower = run.unwrapped_models[0].visual.thinker.audio_tower
    a, b = tower.proj1.modules_to_save["default"], tower.proj2.modules_to_save["default"]
    optim = torch.optim.SGD(run.exp3.params.values(), lr=0.01)
    # An initial silent microbatch can have zero gradient.
    (b(a(torch.ones(1, 2))) * 0).sum().backward()
    values = b(a(torch.ones(1, 2)))
    loss, _, _ = run.loss_func(values, labels=torch.tensor([[7, 6]]))
    loss.backward()
    optim.step()
    run.save_checkpoint(3)
    report = json.loads((tmp_path / "exp3_verified.json").read_text())
    assert report["first_save_change_tokens"] == 1
    assert report["first_save_loss_errors"] == 0
    assert len(report["verified_adapter_tensors"]) == 4
    out = tmp_path / "checkpoint-3"
    saved = safe.load_file(out / "adapter_model.safetensors")
    assert torch.equal(saved["base_model.model.thinker.audio_tower.proj1.weight"], a.weight)
    assert torch.equal(saved["base_model.model.thinker.audio_tower.proj2.bias"], b.bias)
    assert "thinker.lm_head" in json.loads((out / "adapter_config.json").read_text())["modules_to_save"]
    with torch.no_grad():
        b.weight.zero_()
    with pytest.raises(RuntimeError, match="proj2"):
        exp.check_adapter(out, run.exp3.params)


def test_fail_closed(tmp_path):
    model = fake_model()
    model.visual.thinker.visual.requires_grad_(True)
    with pytest.raises(RuntimeError, match="意外解冻"):
        exp.audio_parameters(model)
    model.visual.thinker.audio_tower.proj1.requires_grad_(False)
    with pytest.raises(RuntimeError, match="仍冻结"):
        exp.audio_parameters(model)
    run = trainer(tmp_path, ignore_scale=True)
    run.loss_func(torch.ones(1, 2), labels=torch.tensor([[6, 7]]))
    with pytest.raises(RuntimeError, match="loss 检查异常 1"):
        run.save_checkpoint(3)
    assert not (tmp_path / "exp3_verified.json").exists()
    run = trainer(tmp_path)
    run.loss_func(torch.ones(1, 2), labels=torch.tensor([[6, 7]]))
    with pytest.raises(RuntimeError, match="有效梯度"):
        run.save_checkpoint(3)
