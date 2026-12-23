"""Integrate identity only within the trade branch, preserving side and order totals."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlscore16 import OUT, SPLITS, TAIL, load, losses, old, path, score, shift, truth, units
from scipy.special import expit


def main():
    b, z, d, _ = load()
    label, _, valid = truth(b)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    plan = units(dict(r=ids), r, dict(all=valid))
    with np.load(path("data")) as a:
        q, i = a["q"], a["i"]
    with np.load(path("value")) as f:
        feats = dict(f)
    rows = []
    group = q * 2 + i // 5
    count = np.bincount(group)[group]
    branch = 3 + 4 * (i // 5)
    with (
        np.load(path("fit")) as model,
        np.load(path("pair")) as joint,
        np.load(old("hybrid")) as ref,
        np.load(TAIL) as tail,
    ):
        for split in SPLITS:
            k = split + "_"
            anchor = tail[k + "finish"]
            prob = ref[k + "adjust_order"][:, -1]
            risk = joint[split][:, 1]
            flat = prob[q, branch] / count
            costs = {"reference": losses(b["win"], anchor)}
            for name, x in feats.items():
                coef = model[k + name]
                eta = coef[:, :1] + np.c_[np.zeros(len(label)), coef[:, 1:11]]
                avg = (expit(eta) * prob).sum(1)
                diff = expit(eta[q, branch] + np.einsum("ij,ij->i", x, coef[q, 11:])) - expit(eta[q, branch])
                learned = avg + np.bincount(q, weights=risk * diff)
                uniform = avg + np.bincount(q, weights=flat * diff)
                for power in (1, 4):
                    costs[name + str(power)] = losses(b["win"], shift(anchor, learned, uniform, power))
            score(rows, d, plan, split, "identity", costs, ["win", "log"], "reference")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlroster.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
