#!/usr/bin/env python3
"""按训练协议预检全量 JSONL。全部通过后原地统一为 Entity Reference 版 Prompt。

python3 -u Data-Scripts/check_train_prompt.py datasets/1224/sft_entity/train.jsonl --workers 32
"""
from update_train_prompt import main


if __name__ == "__main__":
    main(preflight=True)
