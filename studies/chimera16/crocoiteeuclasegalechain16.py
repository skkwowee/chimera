"""Price a return, immediate countertrade, and responder position on training folds."""

import numpy as np
import pandas as pd
from crocoiteeuclasegalereturn16 import FILE, OUT, SPLITS, actual, load, score
from crocoiteeuclasejadeeval16 import PRED, losses, m, roles


def main():
    b, z, d, plan = load()
    y, tie, _ = actual(b)
    feats, _ = roles(b, z)
    k = b["killer"]
    sign = np.where(k < 5, -1, 1)
    actor = (1 - k // 5)[:, None] * 5 + np.arange(5)
    idx = np.arange(len(k))[:, None]
    rows = []
    with np.load(FILE) as bank, np.load(PRED) as prev:
        for split in SPLITS:
            vals = {key: prev[split + "_" + key] for key in ("bare", "base", "agate")}
            for name in ("first", "chain", "site", "rich"):
                u = np.broadcast_to(sign[:, None, None], (len(k), 5, 1))
                h = np.concatenate([u, np.zeros_like(u)], 2)
                c = np.concatenate([u, u], 2)
                if name == "first":
                    h = c = u
                if name in ("site", "rich"):
                    v = feats[name][idx, actor]
                    h = np.concatenate([h, v], 2)
                    c = np.concatenate([c, np.zeros_like(v)], 2)
                x = np.concatenate([h, c], 1)
                label = np.einsum("ij,ijk->ik", np.c_[y[:, :, 1], y[:, :, 2]], x)
                pred = np.zeros((len(k), 11))
                for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                    use = tr & ~tie
                    xx, st = m.transform(b["state"], use)
                    beta = m.logistic(np.c_[xx, 4 * label[use]], b["win"][use], penalty=120)
                    j = xx.shape[1]
                    base = st(b["state"][te]) @ beta[:j]
                    pred[te] = m.expit(np.c_[base, base[:, None] + 4 * (x[te] @ beta[j:])])
                for mode in ("instant", "wrong", "pad", "reverse", "flat"):
                    q = bank[split + "_" + mode]
                    p = np.c_[1 - q[:, :, 0].sum(1), q[:, :, 1], q[:, :, 2]]
                    np.testing.assert_allclose(p.sum(1), 1, atol=1e-9)
                    vals[name + "_" + mode] = (p * pred).sum(1)
            costs = {j: losses(b["win"], v) for j, v in vals.items()}
            for ref in ("bare", "first_instant", "chain_instant"):
                score(rows, d, {"all": plan["all"]}, split, "response", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegalechain.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
