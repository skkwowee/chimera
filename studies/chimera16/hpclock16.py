"""Separate half-second, two-second and long-window health changes."""

import sys

from bind16 import HP
from trail16 import run

GROUPS = dict(step=[35], short=[62], long=[73], recent=[35, 62], changes=HP[1:])
assert GROUPS["recent"] + GROUPS["long"] == GROUPS["changes"]

if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, "hpclock", GROUPS)
