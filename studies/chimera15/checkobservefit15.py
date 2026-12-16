"""Compare per-player replay states and matched zero, timing and teammate controls."""

from checkduration15 import main
from observefit15 import MODES

if __name__ == "__main__":
    main("observefit", MODES, [("zero", k) for k in MODES[1:]] + [("peer", "all"), ("now", "all")])
