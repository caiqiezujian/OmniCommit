#!/usr/bin/env python3
"""Optional explicit download of the local MMS backbone plus selected adapters. CC BY-NC 4.0."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign.ctc import MMS_LANGUAGES


REVISION = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"


def files_for(langs):
    return ["config.json", "model.safetensors", "preprocessor_config.json", "tokenizer_config.json",
            "vocab.json", "special_tokens_map.json", "README.md",
            *(f"adapter.{MMS_LANGUAGES[lang]}.safetensors" for lang in sorted(set(langs)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="本地 MMS 模型目录")
    parser.add_argument("--languages", nargs="+", choices=sorted(MMS_LANGUAGES),
                        default=list(MMS_LANGUAGES), help="默认 19 种，按需可指定 ar th")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    files = files_for(args.languages)
    print("[下载] facebook/mms-1b-all，许可 CC BY-NC 4.0，语种", *args.languages, flush=True)
    snapshot_download("facebook/mms-1b-all", revision=REVISION, local_dir=args.directory,
                      allow_patterns=files, max_workers=4)
    for filename in files:
        path = args.directory / filename
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"下载不完整 {path}")
    print("[完成]", args.directory.resolve())


if __name__ == "__main__":
    main()
