"""CPU regressions for the cache and launcher. No checkpoint or GPU required."""
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import offline_cache
import train


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def convert_tokens_to_ids(self, text):
        assert text == "<|im_end|>"
        return 999999


class OfflineTests(unittest.TestCase):
    def make_template(self, native):
        registry = SimpleNamespace(TEMPLATE_MAPPING={"qwen3_omni": SimpleNamespace()},
                                   register_template=lambda meta: None)
        with patch.dict(sys.modules, {
            "swift.llm.template.register": registry,
            "swift.llm.template.template.qwen": SimpleNamespace(Qwen3OmniTemplate=native),
        }):
            module = runpy.run_path(str(offline_cache.PLUGIN))
        self.assertEqual(module["meta"].template_type, offline_cache.TEMPLATE)
        template = module["meta"].template_cls()
        template.processor = SimpleNamespace(feature_extractor=SimpleNamespace(hop_length=160, n_samples=480000))
        return template

    def test_whole_audio_after_30_seconds_and_short_audio_afterwards(self):
        class Native:
            is_training = False

            def replace_tag(self, media_type, index, inputs):
                return ["<|audio_start|><|audio_pad|><|audio_end|>"]

            def _encode(self, inputs):
                self.replace_tag("audio", 0, inputs)
                limit = self.processor.feature_extractor.n_samples
                frames = min(len(inputs.audios[0]), limit) // 160
                return {"feature_attention_mask": SimpleNamespace(sum=lambda: frames),
                        "input_features": SimpleNamespace(shape=(1, 128, frames))}

        template = self.make_template(Native)
        for samples in (418080, 552800, 552897, 16000):
            encoded = template._encode(SimpleNamespace(audios=[range(samples)]))
            self.assertEqual(encoded["input_features"].shape[-1], samples // 160)
        with self.assertRaisesRegex(ValueError, "未完整编码"):
            template._encode(SimpleNamespace(audios=[range(0)]))

    def test_silence_supervises_one_end_token_only(self):
        class Native:
            is_training = True
            tokenizer = Tokenizer()

            def _encode(self, inputs):
                prefix = self.tokenizer.encode("录音和提示<|im_start|>assistant\n")
                body = self.tokenizer.encode(inputs.messages[-1]["content"]) + [999999, 10]
                return dict(input_ids=prefix + body, labels=[-100] * len(prefix) + body,
                            loss_scale=[0.] * len(prefix) + [1.] * len(body),
                            feature_attention_mask=SimpleNamespace(sum=lambda: 100),
                            input_features=SimpleNamespace(shape=(1, 128, 100)))

        template = self.make_template(Native)
        for text in ("你好。\n下一句", "", "36度。"):
            inputs = SimpleNamespace(audios=[range(16000)], messages=[{"role": "assistant", "content": text}])
            encoded = template._encode(inputs)
            offline_cache.check_labels(encoded, template.tokenizer, text)
            supervised = [label for label in encoded["labels"] if label != -100]
            if text:
                self.assertEqual(supervised, template.tokenizer.encode(text) + [999999, 10])
            else:
                self.assertEqual(supervised, [999999])
                self.assertEqual(sum(encoded["loss_scale"]), 1.)
                self.assertEqual(encoded["input_ids"][-2:], [999999, 10])
                for labels in ([-100, -100], [999999, 10], [10, -100]):
                    bad = dict(encoded, labels=encoded["labels"][:-2] + labels)
                    with self.assertRaises(ValueError):
                        offline_cache.check_labels(bad, template.tokenizer, text)

    def test_preflight_includes_late_silence_and_handles_single_class(self):
        self.assertEqual(offline_cache.probe_indices(371556, 351555, 0), [0, 351555])
        self.assertEqual(offline_cache.probe_indices(3, 0, 2), [0, 2])
        self.assertEqual(offline_cache.probe_indices(1, 0, -1), [0])
        self.assertEqual(offline_cache.probe_indices(4, -1, 0), [0, 1])

    def test_only_transcript_and_eos_are_supervised(self):
        tok = Tokenizer()
        text = " 36度，现在，\n然后下午2点半。"
        prompt = tok.encode("录音和指令<|im_start|>assistant\n")
        end = tok.convert_tokens_to_ids("<|im_end|>")
        body = tok.encode(text) + [end, 10]
        ids = prompt + body
        labels = [-100] * len(prompt) + body
        encoded = dict(input_ids=ids, labels=labels)
        offline_cache.check_labels(encoded, tok, text)
        for pos in (0, len(prompt) + 1, len(ids) - 2):
            bad = labels.copy()
            bad[pos] = ids[pos] if pos == 0 else -100
            with self.assertRaises(ValueError):
                offline_cache.check_labels(dict(input_ids=ids, labels=bad), tok, text)
        with self.assertRaises(ValueError):
            offline_cache.check_labels(encoded, tok, text.replace("\n", " "))

    def test_missing_audio_identifies_record(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "第 15 条录音"):
            offline_cache.measure({"audios": [str(Path(tmp) / "missing.wav")]}, 14, "unused")

    def test_cache_version_and_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(offline_cache, "version", return_value="3.12.1"):
            base = Path(tmp)
            for name in ("state.json", "dataset_info.json", "config.json"):
                (base / name).write_text("{}")
            original = offline_cache.signature(base)
            (base / offline_cache.MANIFEST).write_text(json.dumps({"encoding": original}))
            self.assertEqual(offline_cache.read_manifest(base, base)["encoding"], original)
            (base / "tokenizer_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "不一致"):
                offline_cache.read_manifest(base, base)

    def test_plan_uses_packed_count_and_integer_accumulation(self):
        self.assertEqual(train.choose_batch(96000, 16, 200), 480)
        self.assertEqual(train.choose_batch(92889, 16, 200), 464)
        self.assertEqual(train.choose_batch(201, 16, 200), 16)
        self.assertEqual(train.choose_batch(96000, 16, 200, 320), 320)
        for packs, override in [(9, 0), (1024, -16), (1024, 15), (1024, 1040)]:
            with self.assertRaises(ValueError):
                train.choose_batch(packs, 16, 200, override)

    def test_train_uses_only_cache_without_streaming_plugin(self):
        args = SimpleNamespace(cache="offline.cache", model="hf", mcore="base", output="out",
                               pack_length=4096, micro_batch=2, save_interval=20)
        cmd = train.megatron_command(args, 8, 480)
        self.assertIn("swift.cli._megatron.sft", cmd)
        for key, expected in {
            "cached_dataset": "offline.cache", "template": "offline_asr_qwen3_omni", "train_type": "lora",
            "external_plugins": str(offline_cache.PLUGIN),
            "split_dataset_ratio": "0", "strict": "true", "max_epochs": "1", "global_batch_size": "480",
            "packing": "true", "packing_num_proc": "1", "attention_backend": "flash",
            "max_length": "4096", "packing_length": "4096", "loss_scale": "default",
        }.items():
            self.assertEqual(cmd[cmd.index("--" + key) + 1], expected)
        for key in ("--dataset", "--new_special_tokens", "--rlhf_type"):
            self.assertNotIn(key, cmd)


if __name__ == "__main__":
    unittest.main()
