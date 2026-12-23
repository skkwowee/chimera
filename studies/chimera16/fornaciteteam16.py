"""Fornacite. Does team spacing require a bomb possession gate?
Compare CT proximity averaged over living attackers during possession
and unconditionally. Opposite swaps the two sides in the calculation.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align
from carminitehp16 import FILE, damage, labels
from carminiteprice16 import expected
from carminitescore16 import OLD
from pyromorphitebomb16 import inventory
from pyromorphiteprice16 import (
    REF,
    development,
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


def designs(z, w, x):
    held, _ = inventory(z, w)
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    with np.load(RAYS) as f:
        pos = f["pose"][align(f, z), :, :3]
    gap = np.linalg.norm(pos[:, :5, None] - pos[:, None, 5:], axis=3)
    near = np.exp(-gap / 500) * z["live"][:, :5, None] * z["live"][:, None, 5:]

    def summarize(v, n):
        return np.c_[v.max(2).sum(1), v.sum((1, 2))] * (sign / n.clip(min=1))[:, None]

    t = summarize(near, z["live"][:, :5].sum(1))
    c = summarize(near.transpose(0, 2, 1), z["live"][:, 5:].sum(1))
    ok = held.any(1)
    return dict(
        base=x, gate=np.c_[x, sign * ok, t * ok[:, None]], always=np.c_[x, t], opposite=np.c_[x, c], both=np.c_[x, t, c]
    )


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    variants = designs(z, w, x)
    y = labels(z, damage(z)[128])[:, :, 1].reshape(-1, 2, 5).sum(2)[:, :, None]
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f, np.load(OLD) as old:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
            np.testing.assert_array_equal(old[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            sets = old[split][:, :64].reshape(-1, 2, 32).astype(float)
            q = bank[split + "_full128"].astype(float)
            conditional = q[:, :, 3]
            burden = expected(z, sets, conditional)
            pred = {}
            for name, design in variants.items():
                pred.update(price(z, cv, design, b - a, y, {name: burden}, mass))
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for k, c in [
                    ("base", "gate"),
                    ("base", "always"),
                    ("base", "opposite"),
                    ("base", "both"),
                    ("gate", "always"),
                    ("always", "both"),
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "fornaciteteam.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
