"""Train on realized subsets and integrate over held-out predicted subsets."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagatecover16 import BITS, GROUP, MASK, OUT, centered, load
from crocoiteeuclaseagatecover16 import FILE as COVER
from crocoiteeuclaselapisisolate16 import FILE as PRICE
from crocoiteeuclaselapisisolate16 import SPLITS, m, terms
from crocoiteeuclaselapisvalue16 import features
from crocoiteeuclaseopalscore16 import losses, score


def fit(b, split, x, obs, state):
    n = len(obs)
    y = b["win"]
    count = terms(
        b["alive"].reshape(-1, 2, 5).sum(2), b["y"].any(2).reshape(-1, 2, 5).sum(2), b["state"][:, 0], "count"
    )
    extra = np.c_[count, x[obs]]
    pred = np.zeros((n, 1 + extra.shape[1]))
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        xx, st = m.transform(b["state"], tr)
        design = np.c_[xx, 4 * state[tr], 4 * extra[tr]]
        beta = m.logistic(design, y[tr], penalty=120)
        pred[te, 0] = np.c_[st(b["state"][te]), 4 * state[te]] @ beta[: -extra.shape[1]]
        pred[te, 1:] = 4 * beta[-extra.shape[1] :]
    return pred


def main():
    b, z, d, plan = load()
    with np.load(MASK) as a:
        n, mask = a["n"], a["m"]
    ids = np.arange(len(b["win"]))
    target = b["y"].any(2) @ (1 << np.arange(10))
    obs = np.searchsorted(n * 1024 + mask, ids * 1024 + target)
    np.testing.assert_array_equal(n[obs] * 1024 + mask[obs], ids * 1024 + target)
    count = BITS[mask].reshape(-1, 2, 5).sum(2)
    c = terms(b["alive"].reshape(-1, 2, 5).sum(2)[n], count, b["state"][n, 0], "count")
    kit = features(b, z)["kit"]
    kit = kit * np.where(np.arange(10) < 5, -1, 1)[None, :, None]
    gear = centered(n, mask, np.einsum("ni,nij->nj", BITS[mask], kit[n]))
    rows = []
    with np.load(COVER) as f, np.load(MASK) as a, np.load(PRICE) as prices:
        for split in SPLITS:
            laws = {k: a[split + "_" + k] for k in ("instant", "forward", "pad", "uniform")}
            val = {}
            for name in (
                "base",
                "kit",
                "blend",
                "current",
                "instant",
                "slow",
                "reverse",
                "wrong",
                "reach",
                "cue",
                "state",
                "both",
            ):
                state = f["blend_state"] if name in ("state", "both") else np.zeros((len(ids), 0))
                x = (
                    gear[:, :0]
                    if name in ("base", "state")
                    else gear
                    if name == "kit"
                    else f["blend" if name == "both" else name]
                )
                pred = fit(b, split, x, obs, state)
                logit = pred[n, 0] + np.einsum("ij,ij->i", c, pred[n, 1 : 1 + c.shape[1]])
                if x.shape[1]:
                    logit += np.einsum("ij,ij->i", x, pred[n, 1 + c.shape[1] :])
                p = m.expit(logit)
                if name == "base":
                    np.testing.assert_allclose(p, prices[split + "_count_price"][n, GROUP[mask]], atol=1e-7)
                for tag, law in laws.items():
                    if name in ("base", "state") and tag != "instant":
                        continue
                    q = np.bincount(n, weights=p * law, minlength=len(ids))
                    val[name + "_" + tag] = losses(b["win"], q)
                print(split, name, flush=True)
            for ref in ("base_instant", "blend_instant", "state_instant"):
                score(rows, d, {"all": plan["all"]}, split, "price", val, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseagateprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
