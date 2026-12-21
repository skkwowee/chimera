"""Firing-line ablations with identical scoring to Umberscore.

Additionally transfer Umberflow's projected 15s resolution and full
plant adjustment to each candidate. Evaluate both the original Tarn
curve and the navigation-based projection as references. The tilt
and projection are separate exploratory comparisons. No reserve use.
"""

import numpy as np
import pandas as pd
import umberpeek16 as peek
from history16 import OUT, development
from oaknet16 import read
from pinescore16 import loss
from shoalscore16 import checks
from umberflow16 import combine, load, price
from umberscore16 import run


def projection(z, d, s, rows):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    target = np.eye(6)[z["target"][use]]
    frame = d.iloc[r].reset_index(drop=True)
    bank = load(s, r)
    with np.load(OUT / f"tarnmass-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        base = f["team"]
    keep = ("nav", *peek.MAIN, "blend", "roster", "actors", "side", "half", "early")
    with np.load(OUT / f"umbereval-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        laws = {k: f[k] for k in keep}
    for policy in ("clock", "review"):
        start = price(bank, base, policy)
        q = {"curve": start["curve"]}
        for k, law in laws.items():
            q[k] = combine(price(bank, law, policy), start)
            assert q[k].min() >= -1e-7 and np.isfinite(q[k]).all()
            np.testing.assert_allclose(q[k].sum(1), 1.0, atol=1e-6)
        pairs = [("curve", k) for k in keep] + [("nav", k) for k in keep if k != "nav"]
        checks(rows, s, frame, "project", {k: loss(v, target) for k, v in q.items()}, pairs, r >= 0, policy)
        np.savez(OUT / f"umberjoint-{s}-{policy}-local.npz", r=r, **q)


if __name__ == "__main__":
    z = read()
    d = development()[0]
    rows = []
    for s in peek.SPLITS:
        run(z, d, s, rows, peek, "umbereval")
        projection(z, d, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "umbereval.csv", index=False, float_format="%.10f")
