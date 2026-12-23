"""Emission and response controls. Keep own-player event features and
generic geometry throughout. Report unseen-source cases separately."""

import numpy as np
import pandas as pd
from crocoitefrontfirst16 import score, units
from crocoitefronthear16 import FILE, development, g, sample
from crocoitefrontten16 import FILE as TEN
from crocoitefrontten16 import NAMES, OUT


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(TEN) as b:
        for key in ("s", "q", "w", "y"):
            np.testing.assert_array_equal(f[key], b[key])
        s, q, w, y, signal = [f[k] for k in ("s", "q", "w", "y", "signal")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        other = (w != b["i"][q]) & (w != b["j"][q])
        blocked = ~b["view"][q, w].any(1)
        shot = signal[:, 1] > 0.25
        step = signal[:, 7] > 0.25
        plans = units(
            dict(r=ids),
            r[q],
            dict(
                all=q >= 0,
                others=other,
                hidden=other & blocked,
                step=other & blocked & step,
                shot=other & blocked & shot,
                quiet=other & blocked & ~shot & ~step,
            ),
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            score(rows, d, plans, split, "audio", {k: (a - y) ** 2 for k, a in bank.items()}, NAMES, "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontsound.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
