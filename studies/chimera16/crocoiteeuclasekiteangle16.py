"""Separate lane alignment, reverse aim and proximity in likely support events."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclasekiteassist16 import FILE as PREV
from crocoiteeuclasekitelane16 import FILE, OUT, SPLITS, load
from crocoitefeedscore16 import units


def main():
    z, y, sight, d = load()
    ids, r = np.unique(z["r"], return_inverse=True)
    rows = []
    with np.load(FILE) as f, np.load(PREV) as a:
        q = f["r"]
        label = f["label"].astype(float)
        for j in ("r", "j", "label"):
            np.testing.assert_array_equal(f[j], a[j])
        plan = units(dict(r=ids), r[q], dict(all=q >= 0, late=(z["t"] - z["drop"])[q] >= 64))
        for split in SPLITS:
            k = split + "_"
            np.testing.assert_allclose(f[k + "full"], a[k + "full"])
            cost = {key[len(k) :]: losses(label, f[key]) for key in f if key.startswith(k)}
            cost["direct"] = losses(label, a[k + "direct"])
            for ref in ("near", "full"):
                score(rows, d, plan, split, "lanes", cost, ["support", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekiteangle.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
