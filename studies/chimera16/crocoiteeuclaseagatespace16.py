"""Price isolation after conditioning on both teams' casualty counts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagateprice16 import BITS, COVER, MASK, OUT, SPLITS, fit, load, losses, m, score, terms
from crocoiteeuclaseagateshape16 import FILE as SHAPE


def main():
    b, z, d, plan = load()
    with np.load(MASK) as a:
        n, mask = a["n"], a["m"]
    ids = np.arange(len(b["win"]))
    target = b["y"].any(2) @ (1 << np.arange(10))
    obs = np.searchsorted(n * 1024 + mask, ids * 1024 + target)
    count = BITS[mask].reshape(-1, 2, 5).sum(2)
    c = terms(b["alive"].reshape(-1, 2, 5).sum(2)[n], count, b["state"][n, 0], "count")
    rows = []
    with np.load(SHAPE) as f, np.load(COVER) as g, np.load(MASK) as a:
        mid = f["mid"]
        bands = {
            "base": mid[:, :0],
            "reach": g["reach"],
            "mid": mid,
            "wrong": f["wrong"],
            "close": f["close"],
            "wide": f["wide"],
            "state": mid[:, :0],
            "both": mid,
        }
        for j, k in enumerate(("threat", "support", "isolated", "local", "worst", "pressure")):
            bands[k] = mid[:, j : j + 1]
        for split in SPLITS:
            laws = {k: a[split + "_" + k] for k in ("instant", "pad", "uniform")}
            val = {}
            for name, x in bands.items():
                state = f["mid_state"] if name in ("state", "both") else np.zeros((len(ids), 0))
                pred = fit(b, split, x, obs, state)
                logit = pred[n, 0] + np.einsum("ij,ij->i", c, pred[n, 1 : 1 + c.shape[1]])
                if x.shape[1]:
                    logit += np.einsum("ij,ij->i", x, pred[n, 1 + c.shape[1] :])
                p = m.expit(logit)
                for tag, law in laws.items():
                    if name in ("base", "state") and tag != "instant":
                        continue
                    q = np.bincount(n, weights=p * law, minlength=len(ids))
                    val[name + "_" + tag] = losses(b["win"], q)
                print(split, name, flush=True)
            for ref in ("base_instant", "mid_instant", "state_instant"):
                score(rows, d, {"all": plan["all"]}, split, "price", val, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseagatespace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
