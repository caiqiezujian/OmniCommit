"""Only loaded by train_sft_exp3.sh in the experiment's torchrun workers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import omnicommit_fourth_sft_plugin  # noqa: F401  Registers the original template and history mask.
from exp3_training import install
from swift.megatron.trainers import MegatronTrainer
from swift.utils import is_last_rank

install(MegatronTrainer, is_last_rank)
