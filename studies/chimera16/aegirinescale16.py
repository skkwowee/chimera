"""Aegirine. Double training time with precisely the same draws.

Repeat the Plain and Race fits with 960 instead of 480 steps
at the same learning rate, use the same seeds, keep the same
number of examples per update and average the last half again.
Only the iteration budget changes. Development only.
"""

import aegirinerace16 as race


def main():
    assert race.STEPS == 480
    race.STEPS = 960
    race.MAIN = ("plain", "race")
    race.TEST = ()
    race.FILE = race.CACHE / "aegirinescale-paths-local.npz"
    race.run()


if __name__ == "__main__":
    main()
