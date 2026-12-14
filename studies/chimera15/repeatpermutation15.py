"""Matched controls and second seed block for full-roster supervision."""

import numpy as np
from fineplayer15 import objective as control
from permutation15 import MODES, objective
from repeatscene15 import SEEDS as FRESH
from scene15 import SEEDS, main
from swing15 import DEST

if __name__ == "__main__":
    for prefix, seeds, base in [("permutation", SEEDS, "equal"), ("repeatpermutation", FRESH, "repeatequal")]:
        main(prefix + "base", ("partial",), seeds, extra=control, save_players=True)
        np.testing.assert_allclose(
            np.load(DEST / f"{prefix}base-partial.npy"),
            np.load(DEST / f"{base}-partial-partial.npy"),
            rtol=0,
            atol=1e-6,
        )
    main("repeatpermutation", MODES, FRESH, extra=objective, save_players=True)
