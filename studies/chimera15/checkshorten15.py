"""Compare matched rates of shared and player-specific history truncation."""

from checkduration15 import main
from shorten15 import MODES, check

if __name__ == "__main__":
    check()
    main("shorten", MODES, (("scene", "player"), ("team", "player"), ("snapshot", "player")))
