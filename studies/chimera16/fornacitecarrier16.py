"""Fornacite. Transfer site and defender pressure to all decisions.
Use current inventory and sampled geometry. Keep casualty and
survivor damage forecasts identical in every comparison.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align
from carminitehp16 import FILE, damage, labels
from carminiteprice16 import expected
from carminitescore16 import OLD
from pyromorphitebomb16 import inventory, objective, rotate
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
    i = np.arange(len(sign))
    c = held.argmax(1)
    alt = rotate(z["live"])[i, c]
    access = objective(z, w)[0].max(2)
    with np.load(RAYS) as f:
        pos = f["pose"][align(f, z), :, :3]
    ok = held.any(1)

    def profile(k):
        reach = access[i, k]
        delta = pos[:, 5:] - pos[i, k, None]
        distance = np.linalg.norm(delta, axis=2)
        near = np.exp(-distance / 500) * z["live"][:, 5:]
        return np.c_[reach, reach * w["seconds"] / 100, near.max(1), near.sum(1)] * (sign * ok)[:, None]

    real = profile(c)
    fake = profile(alt)
    return dict(
        base=x, site=np.c_[x, real[:, :2]], pressure=np.c_[x, real[:, 2:]], full=np.c_[x, real], wrong=np.c_[x, fake]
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
                    ("base", "site"),
                    ("base", "pressure"),
                    ("base", "full"),
                    ("wrong", "full"),
                    ("site", "full"),
                    ("pressure", "full"),
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "fornacitecarrier.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
