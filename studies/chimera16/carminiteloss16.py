"""Carminite. Compare the price of expected gun damage to surviving
players at three windows with one-second binary injury. Fixed two
second survival horizon for all models, conditional mean plug-in.
"""

import numpy as np
import pandas as pd
from carminitecross16 import FILE as CLASS
from carminitehp16 import FILE, damage, labels
from carminiteprice16 import expected
from carminitescore16 import OLD, rotate, truth
from pyromorphiteprice16 import (
    REF,
    development,
    estimate,
    forms,
    g,
    law,
    load,
    m,
    masks,
    price,
    read,
    roster,
)


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    amounts = damage(z)
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f, np.load(OLD) as old, np.load(CLASS) as binary:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
            np.testing.assert_array_equal(binary[k], z[k])
            np.testing.assert_array_equal(old[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            sets = old[split][:, :64].reshape(-1, 2, 32).astype(float)
            baseline = estimate(z, cv, x, b - a)
            pred = dict(count=(mass * baseline[:, j - i + 5]).sum(1))
            for h in (0, 16, 64, 128):
                y = (truth(z) if not h else labels(z, amounts[h]))[:, :, 1].reshape(-1, 2, 5).sum(2)[:, :, None]
                q = binary[split + "_full"] if not h else bank[split + "_full" + str(h)].astype(float)
                candidates = {"binary" if not h else "hp" + str(h): q[:, :, 3]}
                if h == 128:
                    candidates.update(
                        peer=np.take_along_axis(q[:, :, 3], rotate(z["live"]), 1),
                        wrong=bank[split + "_wrong128"][:, :, 3].astype(float),
                        base=bank[split + "_base128"][:, :, 3].astype(float),
                    )
                choices = {k: expected(z, sets, p) for k, p in candidates.items()}
                if h == 128:
                    choices["direct"] = np.broadcast_to(
                        (q[:, :, 1] * z["live"]).reshape(-1, 2, 5).sum(2)[:, :, None, None], choices["hp128"].shape
                    )
                pred.update(price(z, cv, x, b - a, y, choices, mass))
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for k, c in [("count", k) for k in ("binary", "hp16", "hp64", "hp128")] + [
                    (k, "hp128") for k in ("binary", "hp16", "hp64", "base", "wrong", "peer", "direct")
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "carminiteloss.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
