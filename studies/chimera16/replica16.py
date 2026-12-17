"""Repeat the resource assignment audit with three previously unused noMapPool seeds."""

import sys

from bind16 import GROUPS
from trail16 import run

if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, "replica", GROUPS)
