"""When does the correctly attributed shot history help?
First death scoring split into disjoint exposure intervals.
Each landmark contributes zero after its first death."""

import numpy as np
import pandas as pd
from crocoiteeuclasekyanitefirst16 import OUT, SPLITS, load, score, shot, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    lag = np.where(b["alive"], b["lag"], 129)
    t = lag.min(1)
    ok = (t > 128) | ((lag == t[:, None]).sum(1) == 1)
    start = 32 * np.arange(4)
    risk = (t[:, None] - start).clip(0, 32) / 32
    death = (t[:, None] > start) & (t[:, None] <= start + 32)
    i = np.arange(len(t))
    p = b["killer"]
    hidden = ~b["x"][i, p, :, 10].any(1)
    plan = units(dict(r=ids), r, dict(all=ok, hidden=ok & hidden, open=ok & ~hidden))
    rows = []
    with np.load(shot.FILE) as a:
        for split in SPLITS:
            costs = {}
            for k in shot.MODES:
                rate = a[split + "_" + k + "_rate"].astype(float).sum((1, 2))
                v = risk * rate - death * np.log(rate)
                costs[k] = np.c_[v, v.sum(1), ((1 - np.exp(-rate[:, 0])) - death[:, 0]) ** 2]
            for ref in ["zero", "shot"]:
                score(rows, d, plan, split, "interval", costs, ["a", "b", "c", "d", "time", "early"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyanitebins.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
