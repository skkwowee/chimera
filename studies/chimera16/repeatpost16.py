"""Fresh matched seeds for postplant equipment, withdrawal, and basic progress."""

import sys

from adapter16 import joint14, run
from withdraw16 import builder as withdraw


def builder(h):
    modes = withdraw(h)
    core = modes["person"].copy()
    core[..., 7:] = 0
    return dict(person=modes["person"], peer=modes["peer"], event=core, empty=modes["empty"])


if __name__ == "__main__":
    joint14.SEEDS = (314, 414, 514)
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "repeatpost")
