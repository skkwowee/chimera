"""Measure the added value of contact transitions in the next half second."""

import numpy as np
import pandas as pd
from crocoiteeuclasezephyrscore16 import END, OUT, SPLITS, load, loss, path, score, store, units
from crocoiteeuclasezephyrsequence16 import timeline


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        keep = f["32_valid"] & f["ok"]
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"].astype(float)
        veil = f["32_utility"][:, :, :4].any((1, 2))
        expired = (f["32_expired"] & a["live"]).any(1)
        active = (f["32_persistent"] & a["live"]).any(1)
    groups = units(dict(r=ids), r, dict(all=keep, veil=keep & veil, expired=keep & expired, active=keep & active))
    with np.load(store("veil")) as bank, np.load(store("net")) as net:
        for split in SPLITS:
            curves = timeline(net, split, a)
            vals = {}
            for name in ("race", "clock"):
                vals[name] = loss(a, y, curves[name][0], 64)
            for k in bank.files:
                if k.startswith(split + "_"):
                    name = k[len(split) + 1 : -3]
                    pred = bank[k]
                    vals[name] = loss(a, y, pred, 64)
                    vals["blend_" + name] = loss(a, y, (pred + curves["clock"][0]) / 2, 64)
            for name in ("race", "cover", "recovery"):
                score(rows, d, groups, split, "utility", vals, END, name)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrutility.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
