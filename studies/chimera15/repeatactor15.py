"""Replicate the shared and aligned actor pathways with three new matched seeds."""

from actor15 import check, run
from repeatscene15 import SEEDS

MODES = ("shared", "aligned", "exchange")

if __name__ == "__main__":
    check()
    run("repeatactor", modes=MODES, seeds=SEEDS, batch_size=512)
