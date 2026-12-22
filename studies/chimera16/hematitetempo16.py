"""Hematite. Integrate victim and attacker clocks over casualty prices.

Primary strict round Brier versus collapsed death clocks with equal
capacity. Hold ratings, buy posteriors and death horizons fixed.
Sham preserves death information but assigns random time bins.
"""

import numpy as np
import pandas as pd
from hematitenet16 import path as flat
from hematiteorder16 import MAIN, OUT, SPLITS, TEST, load, path
from history16 import development
from sumacbuy16 import evaluate


def main():
    z = load()
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    rows = []
    for s in SPLITS:
        price = z["price_" + s]
        buy = z["buy_" + s].astype(float)
        targets = {
            "victim": z["ending"] >= 9,
            "attacker": z["ending"] // 3 % 3 > 0,
            "helper": z["ending"] // 3 % 3 == 2,
            "more": z["ending"] % 3 == 2,
        }
        q = {k: {} for k in targets}
        p = {k: z[k + "_" + s] for k in ("direct", "rescue", "beyond", "shrink", "inferred")}
        for k in ("cover",) + MAIN + (TEST if s == "strict" else ()):
            with np.load(flat(s, k) if k == "cover" else path(s, k)) as f:
                for field in ("r", "tick", "v"):
                    np.testing.assert_array_equal(f[field], z[field])
                a = f["pred"]
            law = a[:, :, :18] * buy[:, :, None]
            np.testing.assert_allclose(law.sum((1, 2)), 1, atol=2e-6)
            p[k] = (law * price).sum((1, 2))
            b = law.sum(1).reshape(-1, 2, 3, 3)
            q["victim"][k] = b[:, 1].sum((1, 2))
            q["attacker"][k] = b[:, :, 1:].sum((1, 2, 3))
            q["helper"][k] = b[:, :, 2].sum((1, 2))
            q["more"][k] = b[:, :, :, 2].sum((1, 2))
        with np.load(OUT / f"garnetprice-{s}-local.npz") as g:
            for field in ("r", "tick", "v"):
                np.testing.assert_array_equal(g[field], z[field])
            p["garnet"] = g["flat"]
        p["blend"] = (p["beyond"] + p["order"]) / 2
        for key, bank in {"win": p, **q}.items():
            tests = [(k, "order") for k in bank if k != "order"]
            if key == "win":
                tests += [("beyond", "blend"), ("direct", "blend"), ("garnet", "blend")]
            y = z["win"] if key == "win" else targets[key]
            evaluate(rows, s, "friendly", "all", d, y.astype(float), bank, tests, np.ones(len(d)), task=key)
        np.savez(OUT / f"hematitetempo-{s}-local.npz", r=z["r"], tick=z["tick"], v=z["v"], **p)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hematitetempo.csv", index=False, float_format="%.10f")
    print(out.query("task=='win' and ref=='beyond'").to_string(index=False))


if __name__ == "__main__":
    main()
