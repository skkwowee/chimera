"""Score opponent attribution independently of player-level risk."""

import numpy as np
import pandas as pd
from crocoiteeuclasestridecredit16 import FILE as NET
from crocoiteeuclasestridecredit16 import LABEL, MODES
from crocoiteeuclasestridescore16 import FILE, GRID, OUT, SPLITS, compare, development, sample, score, units


def rates(f, key):
    return {k: f[key + k] for k in MODES}


def main():
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(LABEL) as l:
        rows = compare(a, b, z, d, lambda key: {k: v[:, :3] for k, v in rates(f, key).items()}, dict(base=list(MODES)))
        meta = dict(r=z["r"][a["s"]])
        q = b["q"]
        y = l["y"][:, :, :3]
        r = b["t"]
        u = b["u"]
        plan = units(meta, q, dict(all=q >= 0, multiple=b["live"].sum(1) >= 3))
        named = units(meta, q, dict(killed=y[:, :, 1].any(1)))
        loss = units(meta, q, dict(damaged=y[:, :, 0].any(1)))
        for split in SPLITS:
            costs = {}
            rank = {}
            share = {}
            for k, v in rates(f, split + "_").items():
                pair = v[:, 3:].reshape(len(q), 5, 3)
                p = np.zeros((len(a["q"]), 10, 5, 3))
                p[r, u] = pair
                rev = p.reshape(-1, 2, 5, 5, 3)[:, ::-1].transpose(0, 1, 3, 2, 4).reshape(p.shape)[r, u]
                mid = (pair[:, :, 1] + rev[:, :, 2]) / 2
                gap = ((pair[:, :, 1] - rev[:, :, 2]) ** 2).sum(1)
                costs[k] = np.c_[((pair - y) ** 2).sum(1), ((mid - y[:, :, 1]) ** 2).sum(1), gap]

                def rank_cost(prob, actual):
                    best = (prob == prob.max(1, keepdims=True)) & b["live"]
                    p = prob / prob.sum(1, keepdims=True).clip(1e-12)
                    credit = actual / actual.sum(1, keepdims=True).clip(1e-12)
                    return np.c_[
                        1 - (best * credit).sum(1) / best.sum(1).clip(1), -(credit * np.log(p.clip(1e-9))).sum(1)
                    ]

                rank[k] = rank_cost(pair[:, :, 1], y[:, :, 1])
                share[k] = rank_cost(pair[:, :, 0], y[:, :, 0])
            score(rows, d, plan, split, "edge", costs, ["damage", "death", "frag", "duplex", "disagreement"], "base")
            for group, values in ((named, rank), (loss, share)):
                score(rows, d, group, split, "attribution", values, ["error", "nll"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasestrideedge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
