"""Score conditional branches against unconditional heads and fold rates."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistreturn16 import FILE, GRID, OUT, TRADE, development, sample, score, units
from crocoiteeuclaseechotrade16 import FILE as TIME
from crocoiteeuclaseechotrade16 import MODES, g


def rates(z, d, b, f):
    y = f["y"]
    i = b["s"][b["q"]]
    truth = np.c_[y[:, 6], f["clock"] == 1, f["clock"] == 2, f["lag"] == 1, f["lag"] == 2, f["sight"] * y[:, 2]]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = np.zeros_like(truth, dtype=float)
        for a, c in zip(tr[:, i], te[:, i], strict=True):
            assert not np.any(a & c)
            p[c] = (truth[a].sum(0) + np.array([1, 0.5, 0.5, 0.5, 0.5, 0.5])) / (5 + y[a, 2].sum())
        yield split, p, truth


def risks(f, p, key, rate):
    costs = {}
    for k in MODES:
        v = f[key + k]
        pred = v[:, 3:]
        if k in ("joint", "view"):
            view = pred[:, pred.shape[1] // 2 :].sum(1)
            pred = pred.reshape(len(v), 2, -1).sum(1)
        if k == "aux":
            view = pred[:, 3]
        out = rate * v[:, 2, None]
        if k in ("joint", "view", "aux"):
            out[:, 5] = view
        if k == "lag":
            out[:, 3:5] = pred[:, 1:3]
        if k not in ("view", "lag"):
            out[:, 1:3] = pred[:, 1:3]
        out[:, 0] = pred[:, 1:3].sum(1)
        costs[k] = np.c_[v[:, 2], out]
    for k in ("full", "branch"):
        v = p[key + k]
        out = rate * v[:, 2, None]
        out[:, 0] = v[:, 6]
        costs[k] = np.c_[v[:, 2], out]
    for k in ("clock", "branch", "lag", "joint"):
        kill = costs[k][:, :1]
        costs[k + "_fixed"] = np.c_[kill, kill * rate]
    return costs


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(TIME) as f, np.load(TRADE) as p:
        y = f["y"]
        np.testing.assert_array_equal(y, p["y"])
        q = b["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0))
        known = units(meta, q, dict(kill=y[:, 2] > 0))
        for split, rate, truth in rates(z, d, b, f):
            pp = risks(f, p, split + "_", rate)
            for ref, others, names, cols in [
                ("branch", [*MODES, "full", "branch_fixed"], ["kill", "trade"], [0, 1]),
                ("clock_fixed", ["plain", "clock", "joint", "aux", "wide"], ["early", "late"], [2, 3]),
                ("lag_fixed", ["lag"], ["fast", "slow"], [4, 5]),
                ("joint_fixed", ["joint", "view", "aux"], ["exposed"], [6]),
            ]:
                nameset = dict.fromkeys([ref, *others])
                target = np.c_[y[:, 2], truth][:, cols]
                loss = {k: (pp[k][:, cols] - target) ** 2 for k in nameset}
                score(rows, d, plan, split, "sequence", loss, names, ref)
                loss = {
                    k: (pp[k][:, cols] / pp[k][:, :1].clip(1e-10) - target) ** 2
                    for k in nameset
                    if k not in ("plain", "full")
                }
                if 0 in cols:
                    loss = {k: v[:, 1:] for k, v in loss.items()}
                    names = names[1:]
                score(rows, d, known, split, "conditional", loss, names, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseechoreturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
