"""Measure the value of allocating risks to the right players at fixed counts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagateprice16 import BITS, MASK, OUT, SPLITS, fit, load, losses, m, score, terms
from crocoiteeuclaseagaterange16 import FILE as RANGE
from crocoiteeuclaseagateshape16 import FILE as SHAPE
from crocoiteeuclaseflankscore16 import units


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
    changes = []
    s = b["s"]
    keys, r = np.unique(z["r"][s], return_inverse=True)
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    slices = units(
        dict(r=keys),
        r,
        dict(
            even=size[:, 0] == size[:, 1],
            uneven=size[:, 0] != size[:, 1],
            clutch=size.min(1) == 1,
            teams=size.min(1) > 1,
        ),
    )
    with np.load(SHAPE) as f, np.load(RANGE) as g, np.load(MASK) as a:
        wide = f["wide"]
        for split in SPLITS:
            laws = {k: a[split + "_" + k] for k in ("instant", "pad", "uniform")}
            probs = {}
            for name, x in dict(base=wide[:, :0], wide=wide, wrong=g["wrong"], local=wide[:, 3:4]).items():
                pred = fit(b, split, x, obs, np.zeros((len(ids), 0)))
                logit = pred[n, 0] + np.einsum("ij,ij->i", c, pred[n, 1 : 1 + c.shape[1]])
                if x.shape[1]:
                    logit += np.einsum("ij,ij->i", x, pred[n, 1 + c.shape[1] :])
                p = m.expit(logit)
                for tag, law in laws.items():
                    probs[name + tag] = np.bincount(n, weights=p * law, minlength=len(ids))
            base = probs["baseinstant"]
            effect = probs["wideinstant"] - probs["wideuniform"]
            wrong = probs["wronginstant"] - probs["wronguniform"]
            probs["shift"] = (base + effect).clip(0, 1)
            probs["control"] = (base + wrong).clip(0, 1)
            probs["half"] = (base + 0.5 * effect).clip(0, 1)
            probs["inverse"] = (base - effect).clip(0, 1)
            val = {k: losses(b["win"], v) for k, v in probs.items()}
            for ref in ("baseinstant", "wideinstant"):
                score(rows, d, {"all": plan["all"], **slices}, split, "effect", val, ["win", "log"], ref)
            changes.append(
                dict(
                    split=split,
                    mean_absolute=np.abs(effect).mean(),
                    q90=np.quantile(np.abs(effect), 0.9),
                    over_point=(np.abs(effect) > 0.01).sum(),
                )
            )
            if split == "strict":
                for ix in [effect.argmax(), effect.argmin()]:
                    print(keys[r[ix]], z["t"][s[ix]], base[ix], effect[ix], probs["wideinstant"][ix], b["win"][ix])
    for key, table in [("delta", rows), ("changes", changes)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaseagate" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
