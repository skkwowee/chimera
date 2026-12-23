"""Fornacite. Match damage and death horizons at held misses.
Use Serandite at each duration. Fit on observed deaths and observed
survivor damage in training. At scoring, plug in the unconditional
mean burden across all margins. This deliberately ignores dependence
of survivor damage on the exact margin. Compare with a direct head.
"""

import numpy as np
import pandas as pd
from adamitenet16 import rotate
from fornacitehp16 import FILE, damage, labels
from mimetitefocus16 import development, estimate, forms, g, load, m, read, roster
from seranditenet16 import FILE as PRIOR
from seranditescore16 import scopes, sequence


def price(z, cv, x, delta, y, mass, pred):
    out = {k: np.zeros(len(x)) for k in pred}
    for tr, te in zip(*cv, strict=True):
        tx, st = m.transform(x, tr)
        coef = m.logistic(np.c_[tx, 4 * delta[tr], 4 * y[tr]], z["win"][tr].astype(float), penalty=120)
        common = (st(x[te]) @ coef[:-2])[:, None] + 4 * np.arange(-5, 6) * coef[-2]
        for key, value in pred.items():
            p = m.expit(common + 4 * coef[-1] * value[te, None])
            out[key][te] = (mass[te] * p).sum(1)
    return out


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    w = load(z)
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core = roster(z)[0]
    x = np.c_[core, forms(z, w, core)["only"][0]]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    sign = np.where(ally, -1.0, 1.0) * z["live"]
    amounts = damage(z)
    rows = []
    with np.load(PRIOR) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {}
            for h in (128, 256, 512):
                suffix = str(h)
                rate, mass, _, _ = sequence(f[split + "_" + suffix], ally)
                a = labels(z, amounts[h], h)
                delta = (sign * a[:, :, 3]).sum(1)
                burden = (sign * a[:, :, 1]).sum(1)
                pred["count" + suffix] = (mass * estimate(z, cv, x, delta)).sum(1)
                q = bank[split + "_full" + suffix].astype(float)
                means = {
                    "direct": q[:, :, 0],
                    "joint": q[:, :, 1] * (1 - rate),
                    "peer": np.take_along_axis(q[:, :, 1], rotate(z["live"]), 1) * (1 - rate),
                }
                changes = {k + suffix: (sign * v).sum(1) for k, v in means.items()}
                pred.update(price(z, cv, x, delta, burden, mass, changes))
                print(split, h, round(float(((pred["joint" + suffix] - z["win"]) ** 2).mean()), 7), flush=True)
            pred["blend"] = (pred["joint128"] + pred["joint256"]) / 2
            loss = {k: ((v - z["win"]) ** 2)[:, None] for k, v in pred.items()}
            for scope, i in scopes(z).items():
                for k, c in [
                    (k + s, "joint" + s) for k in ("count", "direct", "peer") for s in ("128", "256", "512")
                ] + [("joint128", a) for a in ("joint256", "joint512", "blend")]:
                    g.summarize(
                        rows, meta.iloc[i], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][i], loss[c][i]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "fornacitespan.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
