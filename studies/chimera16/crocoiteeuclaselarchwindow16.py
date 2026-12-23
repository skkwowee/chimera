"""Test event source, type and recency for time-specific support."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclaselarchdelay16 import DATA, FILE, OUT, SPLITS, labels, load
from crocoitefeedscore16 import units


def main():
    b, z, d, _ = load()
    rows = []
    with np.load(DATA) as a, np.load(FILE) as f:
        q = a["q"]
        ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
        aimed = a["base"][:, 13] >= 0.25
        plan = units(dict(r=ids), r[q], dict(all=q >= 0, aimed=aimed))
        for split in SPLITS:
            for task, y in labels(a).items():
                prefix = split + "_" + task + "_"
                val = {k[len(prefix) :]: losses(y.astype(float), f[k]) for k in f if k.startswith(prefix)}
                for ref in ("fresh", "base"):
                    score(rows, d, plan, split, task, val, ["brier", "log"], ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselarchwindow.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
