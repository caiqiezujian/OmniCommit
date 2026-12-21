"""离线合并的输入、输出及失败保护。无需下载模型或使用显卡。"""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("offline_merge", Path(__file__).resolve().parents[1] / "merge_lora.py")
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)


class MergeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.train = self.root / "train"
        self.ckpt = self.train / "v0-run" / "checkpoint-200"
        self.ckpt.mkdir(parents=True)
        self.base = self.root / "base"
        self.base.mkdir()
        self.out = self.root / "output"
        self.args = merge.parse_args(["200", "--train-dir", str(self.train),
                                     "--output-root", str(self.out), "--device-map", "cpu"])
        (self.ckpt / "args.json").write_text(json.dumps({"model": str(self.base)}))

    def test_fourth_arguments_override_defaults_before_torch_import(self):
        target = self.out / "final"
        paths = [str(self.base), str(self.ckpt), str(target)]
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}), patch.object(merge, "run") as run:
            self.assertEqual(merge.main(["--base", "old", "--output-root", "unused", *paths,
                                         "--gpu-ids", "3,4", "--check-only"]), 0)
            args = run.call_args.args[0]
            self.assertEqual((args.base, args.checkpoint, args.output), (str(self.base), str(self.ckpt), target))
            self.assertTrue(args.check_only)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,4")
            self.assertEqual(merge.main([*paths, "--device-map", "cpu"]), 0)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            merge.parse_args([*paths[:2], "another-checkpoint", paths[-1]])
        self.assertIn(str(self.ckpt), error.getvalue())
        self.assertIn("another-checkpoint", error.getvalue())

    def test_slow_stage_reports_writes_and_cancels_diagnostics_on_failure(self):
        (self.root / "model-00001-of-00002.safetensors").write_bytes(b"test")
        tick = threading.Event()
        lines = []

        def capture(message):
            lines.append(message)
            if "[进行中]" in message:
                tick.set()

        with patch.object(merge, "log", capture), patch.object(merge, "faulthandler") as handler:
            with self.assertRaisesRegex(ValueError, "模拟中断"):
                with merge.diagnostic_stage("写入权重", saving=self.root, interval=0.01):
                    self.assertTrue(tick.wait(3))
                    raise ValueError("模拟中断")
            handler.dump_traceback_later.assert_called_once_with(60, repeat=True, file=sys.stderr, exit=False)
            handler.cancel_dump_traceback_later.assert_called_once()
        self.assertIn("[开始] 写入权重", lines[0])
        self.assertIn("当前分片文件 1 个", lines[1])
        self.assertIn("[失败] 写入权重，耗时", lines[-1])

    def test_exact_step_or_explicit_path_when_ambiguous(self):
        (self.train / "v1-run" / "checkpoint-2000").mkdir(parents=True)
        self.assertEqual(merge.checkpoint("200", (self.train,)), self.ckpt)
        self.assertEqual(merge.checkpoint("200", (self.ckpt.parent,)), self.ckpt)
        with self.assertRaisesRegex(ValueError, "未找到"):
            merge.checkpoint("20", (self.train,))
        (self.train / "v1-run" / "checkpoint-200").mkdir()
        with self.assertRaisesRegex(ValueError, "多个"):
            merge.checkpoint("200", (self.train,))
        self.assertEqual(merge.checkpoint(str(self.ckpt), (self.train,)), self.ckpt)

    def test_validate_adapter_pairs_and_shapes(self):
        layer = "thinker.model.layers.0.self_attn.q_proj"
        weights = {layer + ".weight": (16, 12)}
        a, b = (f"base_model.model.{layer}.lora_{side}.weight" for side in "AB")
        valid = {a: (8, 12), b: (16, 8)}
        merge.check_pairs(weights, valid, 8)
        for broken in ({}, {a: (8, 12)}, {b: (16, 8)}, {**valid, b: (8, 16)}, {"other": (1,)}):
            with self.assertRaises(ValueError):
                merge.check_pairs(weights, broken, 8)
        with self.assertRaises(ValueError):
            merge.check_pairs({}, valid, 8)

    def test_reject_streaming_and_wrong_rank(self):
        (self.base / "config.json").write_text('{"model_type":"qwen3_omni_moe"}')
        (self.ckpt / "adapter_config.json").write_text('{"peft_type":"LORA","r":8}')
        for training in ({"new_special_tokens": ["<|WAIT|>"]}, {"template": "fourth"}, {"lora_rank": 4}):
            with self.assertRaises(ValueError):
                merge.preflight(self.base, self.ckpt, training)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "需要 safetensors")
    def test_real_shard_headers_and_bad_index(self):
        from safetensors import serialize

        mapping = {"layer.a": "a.safetensors", "layer.b": "b.safetensors"}
        index = self.base / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": mapping}))
        for key, filename in mapping.items():
            data = serialize({key: {"dtype": "float32", "shape": [2], "data": bytes(8)}})
            (self.base / filename).write_bytes(data)
        with redirect_stdout(io.StringIO()) as log:
            self.assertEqual(merge.shapes(self.base, "model"), {"layer.a": (2,), "layer.b": (2,)})
        self.assertIn("[读取分片 1/2] a.safetensors", log.getvalue())
        self.assertIn("[分片完成 2/2]", log.getvalue())
        for bad in ({"layer.a": "../a.safetensors"}, {**mapping, "missing": "a.safetensors"},
                    {"layer.b": "a.safetensors"}, {"layer.c": "missing.safetensors"}):
            index.write_text(json.dumps({"weight_map": bad}))
            with redirect_stdout(io.StringIO()), self.assertRaises((ValueError, FileNotFoundError)):
                merge.shapes(self.base, "model")

    def test_check_only_and_failed_export_never_publish(self):
        tokenizer = SimpleNamespace(get_vocab=lambda: {"eos": 1}, eos_token_id=1, pad_token_id=0)
        features = SimpleNamespace(sampling_rate=16000, feature_size=128, hop_length=160, n_fft=400, n_samples=480000)
        processor = SimpleNamespace(tokenizer=tokenizer, feature_extractor=features, chat_template="asr")
        loader = SimpleNamespace(from_pretrained=lambda *a, **kw: processor)

        def save(base, adapter, stage, *args):
            self.assertEqual((base, adapter), (self.base, self.ckpt))
            stage.mkdir()
            (stage / "config.json").write_text("{}")

        with redirect_stdout(io.StringIO()) as log, patch.dict(sys.modules, {"transformers": SimpleNamespace(
                AutoProcessor=loader, AutoTokenizer=loader)}), patch.object(merge, "preflight", return_value=({}, {})), \
                patch.object(merge, "export", side_effect=save) as export:
            self.args.check_only = True
            merge.run(self.args)
            export.assert_not_called()
            self.assertFalse(self.out.exists())
            self.assertIn("[仅检查]", log.getvalue())
            self.args.check_only = False
            with self.assertRaisesRegex(ValueError, "导出模型"):
                merge.run(self.args)
            self.assertEqual(list(self.out.iterdir()), [])
            with patch.object(merge, "verify"):
                merge.run(self.args)
            manifest = self.out / "checkpoint-200/merge_info.json"
            self.assertEqual(json.loads(manifest.read_text(encoding="utf-8"))["adapter"], str(self.ckpt))
            with self.assertRaises(FileExistsError):
                merge.run(self.args)
            self.assertEqual(export.call_count, 2)
            self.assertTrue(manifest.exists())
            self.assertIn("[合并完成] 总耗时", log.getvalue())
            self.args = merge.parse_args([str(self.base), str(self.ckpt), str(self.out / "my-model")])
            with patch.object(merge, "verify"):
                merge.run(self.args)
            self.assertTrue((self.out / "my-model" / "merge_info.json").is_file())


if __name__ == "__main__":
    unittest.main()
