"""Round and series audit, excluding recent exchanges and feed roles."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteglancesound16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        u, y = f["u"], f["y"]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        clean = ~f["active"] & ~f["role"] & f["alt"]
        plan = units(dict(r=ids), r, dict(all=u >= 0, clean=clean, hidden=clean & f["screen"]))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {key[len(split) + 1 :]: f[key].astype(float) for key in f.files if key.startswith(split + "_")}
            loss = {k: (v - y) ** 2 for k, v in pred.items()}
            for ref in ("mute", "all"):
                score(rows, d, plan, split, ref, loss, ["fast", "lead", "contact", "kill", "death", "dead"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteglancenoise.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
