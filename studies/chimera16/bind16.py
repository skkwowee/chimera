"""Bind intact movement trajectories to different resource and health histories."""

import sys

from trail16 import run

# Original 35 channels, 19 social interaction channels and two trailing blocks of 11.
HP = [6, 35, 54 + 8, 65 + 8]
GEAR = [7, 8, 9]
FULL = list(range(76))
CONTEXT = sorted(set(FULL) - set(HP + GEAR))
GROUPS = dict(health=HP, economy=GEAR, resources=HP + GEAR, context=CONTEXT, identity=FULL)
assert sorted(CONTEXT + HP + GEAR) == FULL


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, "bind", GROUPS)
