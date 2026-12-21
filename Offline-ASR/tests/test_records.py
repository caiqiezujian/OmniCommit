import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import records


def example():
    return {
        "audios": ["recordings/1#2.wav"],
        "messages": [
            {"role": "user", "content": "<audio>Transcribe into lines."},
            {"role": "assistant", "content": " 36度，现在，\n然后下午2点半。\n", "loss": 0},
        ],
        "rejected_response": "三十六度",
        "extra": True,
    }


class RecordTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "train.jsonl"

    def read(self, text):
        self.path.write_text(text, encoding="utf-8-sig")
        return list(records.iter_records(self.path))

    def test_only_positive_fields_and_exact_text(self):
        raw = json.dumps(example(), ensure_ascii=False)
        rows = self.read(raw + "\n" + raw + "\n")
        expected = {
            "audios": [str(self.path.parent / "recordings" / "1#2.wav")],
            "messages": [
                {"role": "user", "content": "<audio>Transcribe into lines."},
                {"role": "assistant", "content": " 36度，现在，\n然后下午2点半。\n"},
            ],
        }
        self.assertEqual(rows, [(1, expected), (2, expected)])

    def test_array_can_cross_any_buffer_boundary(self):
        row = example()
        row["audios"] = [str(self.path.parent / "x.wav")]
        row["messages"][1]["content"] = '说 "[],{}"。\nこんにちは!'
        expected = self.read(json.dumps(row))
        for block in (1, 7, 30, 4096):
            with self.subTest(block=block), patch.object(records, "_BLOCK", block):
                actual = self.read(" \n" + json.dumps([row, row], indent=2))
                self.assertEqual(actual, expected + [(2, expected[0][1])])

    def test_bad_examples_report_line(self):
        valid = json.dumps(example())
        for bad in (
            {}, {"audios": []}, {"audios": ["a", "b"]}, {"audios": [" "]},
            {"audios": ["omnicommitaudio:v1:abc"]}, {"audios": ["https://host/a"]},
            {"messages": example()["messages"][::-1]}, {"messages": []},
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "第 2 行"):
                self.read(valid + "\n" + json.dumps({**example(), **bad} if bad else {}))
        for i, content in ((0, "missing"), (0, "<audio><audio>"), (1, " "), (1, "<audio>"), (1, "<|WAIT|>")):
            row = example()
            row["messages"][i]["content"] = content
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, "第 2 行"):
                self.read(valid + "\n" + json.dumps(row))

    def test_empty_or_malformed_input_fails_instead_of_skipping(self):
        valid = json.dumps(example())
        for text in ("", "[]", "[", valid + "\n\n", valid + "\n{", "[" + valid,
                     "[" + valid + ",]", "[" + valid + " {}]", "[" + valid + "]{}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.read(text)
        with self.assertRaisesRegex(ValueError, "第 2 条"):
            self.read("[" + valid + ",{}]")


if __name__ == "__main__":
    unittest.main()
