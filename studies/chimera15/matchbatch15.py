"""Regenerate only the affected compact rotation comparisons with equal batch sizes."""

from actor15 import run
from compactactor15 import Compact, check
from repeatactor15 import MODES, SEEDS

if __name__ == "__main__":
    check()
    run("compactactor", Compact, modes=("aligned", "local", "shared"), batch_size=512)
    run("repeatactor", modes=MODES, seeds=SEEDS, batch_size=512)
