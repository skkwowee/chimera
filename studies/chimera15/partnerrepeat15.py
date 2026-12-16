"""Repeat the ten-second velocity assignment contrast with six new seeds."""

import sys

from partner15 import run
from partnerlong15 import check, view
from steadyassign15 import FRESH

SEEDS = (17641, 17642, 17643, 17644, 17645, 17646)
MODES = ("moving", "swapped")

if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    assert not set(SEEDS).intersection(FRESH)
    if "--score" in sys.argv:
        from checksteady15 import main

        main(transfer, False, study=("partnerrepeat", MODES))
    else:
        check()
        run(transfer, "--test" in sys.argv, 2, view, MODES, "partnerrepeat", SEEDS)
