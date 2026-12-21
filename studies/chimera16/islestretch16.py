"""Longer three-seed refits to diagnose undertraining. Development only.

Increasing the number of random draws changes the sampled schedule,
including early steps. Evaluate four fixed milestones separately from
the original schedule. Use the same splits, network and learning rate.
"""

from unittest.mock import patch

import havennet16
import islenet16
import torch
from history16 import OUT
from islegrid16 import SPLITS

STEPS = (200, 400, 600, 900)


def path(split, key="linked"):
    assert key == "linked"
    return OUT / f"islestretch-{split}-{key}-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    z = islenet16.read()
    with (
        patch.object(havennet16, "POINTS", STEPS),
        patch.object(islenet16, "POINTS", STEPS),
        patch.object(islenet16, "path", path),
    ):
        for split in SPLITS:
            islenet16.train(z, "linked", split)


if __name__ == "__main__":
    main()
