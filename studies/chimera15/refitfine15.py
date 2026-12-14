"""Compact refit for the six-seed equal-loss mixture after reproduce15.py."""

import numpy as np
from fineplayer15 import FRESH, SEEDS, main, objective
from refitscene15 import verify
from swing15 import DEST

if __name__ == "__main__":
    main("refitfine", ("partial",), (*SEEDS, *FRESH), extra=objective)
    verify(np.load(DEST / "refitfine-partial.npy"))
