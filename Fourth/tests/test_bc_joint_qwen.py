"""Check the mixed-language Qwen input contract independently of model weights."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import joint_qwen as joint


def monotone(raw):
    return np.maximum.accumulate(raw).tolist()


class Processor:
    def __init__(self):
        self.calls = []

    def encode_timestamp(self, text, lang):
        self.calls.append((text, lang))
        tokens = text.split()
        return tokens, joint.PREFIX + joint.PAIR.join(tokens) + joint.PAIR

    def parse_timestamp(self, words, raw):
        fixed = monotone(raw)
        return [dict(text=w, start_time=fixed[2*i], end_time=fixed[2*i+1]) for i, w in enumerate(words)]


class JointTests(unittest.TestCase):
    def test_phrase_specific_languages_with_one_prefix_and_preserved_raw_times(self):
        proc = Processor()
        phrases = [("我", "Chinese"), ("잠시만요", "Korean"), ("ok then", "English")]
        item = joint.encode(proc, phrases)
        self.assertEqual(proc.calls, phrases)
        self.assertEqual(item, (["我", "잠시만요", "ok", "then"], [1, 1, 2],
                                joint.PREFIX + joint.PAIR.join(["我", "잠시만요", "ok", "then", ""])))
        data = [0, 480, 400, 880, 960, 1440, 1280, 1600]
        parts, check = joint.decode(item, data, 1600, monotone)
        self.assertEqual([p[0]["text"] for p in parts], ["我", "잠시만요", "ok"])
        self.assertEqual(parts[1][0]["start_ms"], 400)  # native output 480 is diagnostic only
        self.assertTrue(check["valid"])
        self.assertEqual(check["max_move_ms"], 160)
        with self.assertRaisesRegex(ValueError, "timestamp count"):
            joint.decode(item, data[:-1], 1600, monotone)
        with self.assertRaisesRegex(ValueError, "tokenize"):
            joint.encode(proc, [(" ", "Chinese")])

    def test_legacy_numerical_gate_allows_individual_zeros_not_empty_phrases(self):
        raw = [7200, 7200, 7440, 7680, 7680, 8080]
        self.assertEqual(joint.native_check(raw, [3], 8000, monotone),
                         dict(valid=True, zero_words=1, changed_turns=1, max_move_ms=0))
        self.assertFalse(joint.native_check(raw, [3], 7999, monotone)["valid"])
        self.assertFalse(joint.native_check(raw, [1, 2], 8100, monotone)["valid"])
        moved = joint.native_check([10, 1080, 890, 960], [2], 2000, monotone)
        self.assertEqual(moved["changed_turns"], 1)
        self.assertEqual(moved["max_move_ms"], 190)
        self.assertFalse(joint.native_check([0, 240, 160, 480], [2], 520, lambda x: x.tolist())["valid"])

    def test_native_parser_writes_corrected_intervals_and_rejects_empty_phrases(self):
        raw = [7200, 7200, 7440, 7680, 7680, 8080]
        for sizes, duration, ok in [([3], 8000, True), ([1, 2], 8000, False), ([3], 7999, False)]:
            intervals, info = joint.native_decode((list("abc"), sizes, ""), raw, duration, Processor())
            check = joint.native_check(raw, sizes, duration, monotone)
            self.assertEqual({k: info[k] for k in check}, check)
            self.assertEqual(info["valid"], ok)
            if ok:
                self.assertEqual(intervals, [(7200, 8000)])
                self.assertEqual(info["end_edits"], [[1, 8080, 8000]])
        times, info = joint.native_decode((list("abc"), [2, 1], ""),
                                         [0, 1200, 880, 960, 1040, 1600], 1800, Processor())
        self.assertEqual(times, [(0, 1200), (1200, 1600)])
        self.assertEqual(info["changed_turns"], 1)
        self.assertTrue(info["valid"])
        with self.assertRaisesRegex(ValueError, "count"):
            joint.native_decode((list("a"), [1], ""), [1], 500, Processor())
        parser = SimpleNamespace(parse_timestamp=lambda words, raw: [dict(text="replacement")])
        with self.assertRaisesRegex(ValueError, "sequence"):
            joint.native_decode((list("a"), [1], ""), [1, 2], 500, parser)

    def _batch(self, torch, tensor):
        proc = Processor()
        calls = []

        class Features(dict):
            def to(self, _):
                return self

        def processor(text, audio, return_tensors, padding):
            calls.append((text, audio, return_tensors, padding))
            return Features(input_ids=tensor([[0, 7, 7, 7, 7], [0, 7, 7, 7, 7], [0, 7, 7, 7, 7]]),
                            attention_mask=tensor([[1]*5, [1, 1, 1, 0, 0], [1]*5]))

        def thinker(**_):
            logits = np.zeros((3, 5, 8), dtype=np.float32)
            logits[0, np.arange(5), [0, 1, 2, 3, 5]] = 1
            logits[1, np.arange(5), [0, 2, 4, 6, 7]] = 1
            logits[2, 1, 0] = np.nan
            return SimpleNamespace(logits=tensor(logits))

        model = SimpleNamespace(aligner_processor=proc, processor=processor, timestamp_token_id=7,
                                timestamp_segment_time=80,
                                model=SimpleNamespace(thinker=thinker, device="cpu", dtype="float32"))
        wave = np.ones(16000, dtype=np.float32)
        multi = (wave, [("一", "Chinese"), ("two", "English")], 1000)
        batch = [multi, (wave, [("trois", "French")], 1000), multi]
        first, second, last = joint.infer(model, batch, monotone, torch, lambda items: items)
        self.assertEqual(len(calls), 1)
        self.assertEqual([len(x[0]) for x in calls[0][1]], [16000]*3)
        self.assertEqual([x[1] for x in calls[0][1]], [16000]*3)
        self.assertEqual(first[0][1], [dict(text="two", start_ms=240, end_ms=400)])
        self.assertEqual(second[0][0], [dict(text="trois", start_ms=160, end_ms=320)])
        self.assertIsInstance(last, ValueError)
        first, second, last = joint.infer(model, batch, None, torch, lambda items: items, native=True)
        self.assertEqual(first[0], [(80, 160), (240, 400)])
        self.assertEqual(second[0], [(160, 320)])
        self.assertIsInstance(last, ValueError)

    def test_cpu_shapes_masks_and_bad_logits_are_isolated(self):
        class Tensor(np.ndarray):
            def bool(self):
                return self.astype(bool)

            def sum(self, dim):
                return self.view(np.ndarray).sum(axis=dim)

            def max(self, dim):
                return self.view(np.ndarray).max(axis=dim), self.argmax(axis=dim)

            def masked_fill(self, mask, value):
                return np.where(mask, value, self)

        self._batch(SimpleNamespace(inference_mode=nullcontext, isfinite=np.isfinite),
                    lambda x: np.asarray(x).view(Tensor))

    def test_torch_processor_contract_if_installed(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU torch check")
        self._batch(torch, torch.as_tensor)


if __name__ == "__main__":
    unittest.main()
