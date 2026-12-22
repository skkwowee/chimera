"""Iolite. Six classes per player, including null. Sum Brier over ten.

Controls on the same folds, paired series bootstrap holding predictions
fixed. Later untraded death requires ≥64 ticks of lead to the victim's
loss. First_safe additionally rules out any earlier death. Also score
net side imbalance, identity of victim alone and single-clock overlap.
"""

import numpy as np
import pandas as pd
from anatasescore16 import brier, masks, record
from iolitebank16 import TASK
from iolitenet16 import DIRECT, OUT, SPLIT, TEST, data, read


def scope(z):
    n = len(z["r"])
    _, idx = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    once = np.zeros(n, bool)
    once[idx] = True
    return dict(all=np.ones(n, bool), first=masks(z)["first"], once=once)


def scores(z, q, direct=False):
    ix = DIRECT if direct else tuple(range(7))
    a = q[..., 7:] if direct else q[..., :7]
    b = z["truth"][..., ix].astype(float)
    n = len(q)
    diff = a - b
    loss = brier(a.reshape(n * 10, 5, -1), b.reshape(n * 10, 5, -1)).reshape(n, 10, -1).sum(1)
    out = {TASK[j]: loss[:, t] for t, j in enumerate(ix)}
    for t, j in enumerate(ix):
        if j in (0, 5, 6):
            gap = diff[..., t].sum(3)
            out[TASK[j] + "_victim"] = (gap**2).sum((1, 2))
            side = gap.sum(2)
            out[TASK[j] + "_net"] = (side[:, 0] - side[:, 1]) ** 2
    return out


def main():
    z = data()
    use = scope(z)
    rows = []
    for s in SPLIT:
        a = read(z, s, "hazard")
        q = scores(z, a)
        record(rows, z, s, "hazard", "heads", q, scores(z, a, True), use)
        for k in ("short", "joint") + (TEST if s == "strict" else ()):
            other = scores(z, read(z, s, k), k == "direct")
            record(rows, z, s, "hazard", k, q, other, use)
            if k == "direct":
                flat = other
            if k == "sequence":
                record(rows, z, s, k, "direct", other, flat, use)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "iolitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='late_safe' and ref=='heads'").to_string(index=False))


if __name__ == "__main__":
    main()
