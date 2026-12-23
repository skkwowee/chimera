"""Hold pressure constant when changing the casualty distribution.
Three outcome bins describe net T losses, even balance or net CT losses."""

import numpy as np
import pandas as pd
from crocoitecontestvalue16 import context
from crocoiteescrowvalue16 import distribution
from crocoitefrontfirst16 import earliest, integrate, score, units
from crocoitefrontpool16 import FILE, development, g, sample
from crocoitefrontten16 import FILE as SLOT
from crocoitefrontten16 import OUT


def compact(prob):
    return np.c_[prob[:, :5].sum(1), prob[:, 5], prob[:, 6:].sum(1)]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(SLOT) as a:
        s, live, y = [f[k] for k in ("s", "live", "board")]
        np.testing.assert_array_equal(s, a["s"])
        i, j, q, w = [a[k] for k in ("i", "j", "q", "w")]
        h = np.full_like(s, 32)
        _, pressure, win, _ = context(z, d, s, h, j)
        first = earliest(z, s, h, i, j, s >= 0)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids),
            r,
            dict(
                all=s >= 0,
                first=first,
                intact=first & live.all(1),
                even=first & (live[:, :5].sum(1) == live[:, 5:].sum(1)),
            ),
        )
        target = y[:, :3]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            direct, table = integrate(pressure, win, (tr[:, s], te[:, s]), target.argmax(1), 3)
            prices = dict(direct=direct)
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            probs = {}
            for mode, out in bank.items():
                probs[mode] = out[:, :3] / out[:, :3].sum(1, keepdims=True)
                prices[mode + "_raw"] = out[:, 7]
                if mode != "plain":
                    probs[mode + "_slots"] = compact(distribution(out[:, 8:]))
            for mode in ("full", "none"):
                slot = np.zeros(live.shape)
                slot[q, w] = a[split + "_" + mode][:, 0]
                probs[mode + "_independent"] = compact(distribution(slot))
            probs["blend"] = (probs["full"] + probs["full_independent"]) / 2
            for mode, val in probs.items():
                prices[mode] = (val * table).sum(1)
            for ref in ("full", "full_independent"):
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "margin_" + ref,
                    {k: ((v - target) ** 2).sum(1, keepdims=True) for k, v in probs.items()},
                    ["sum"],
                    ref,
                )
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "round_" + ref,
                    {k: ((v - win) ** 2)[:, None] for k, v in prices.items()},
                    ["win"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
