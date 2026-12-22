"""Tantalite. Score five-second survival and its round value.

All 13,169 wound +2 s development clocks, including short rounds.
Conditional intervals use 10,000 fixed-fit series draws. Primary is
the exact set Brier for joint versus independent. Secondary scoring
uses loss counts, named players, opposing pairs, net loss direction,
round and horizons chosen after the five-second fit. Current uses
the same state without a future branch. Wide uses the earlier kill
and trade branch, Angle re-prices that branch with the margin model.
"""

import numpy as np
import pandas as pd
from smithsonitescore16 import GPU, OUT, A, B, complete, development, gather, sample, screen, subset
from tantalitefire16 import FILE as ANGLE
from tantalitehorizon16 import FILE as LONG
from tantaliteprice16 import BITS, IDS, labels
from tantaliteprice16 import FILE as PRICE
from tantaliteset16 import FILE as SET
from tidetail16 import intervals


def loss(rows, z, frame, s, key, pred):
    keys = list(pred)
    cost = np.column_stack(list(pred.values()))
    for scope, ix in [("all", np.arange(len(frame))), ("first", np.unique(z["r"], return_index=True)[1])]:
        val = cost[ix]
        j = keys.index("joint")
        r = intervals(frame.iloc[ix], np.ones(len(ix)), val - val[:, j : j + 1])
        for i, k in enumerate(keys):
            if j == i:
                continue
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task="all_" + key,
                    n=len(ix),
                    model="joint",
                    ref=k,
                    score=val[:, j].mean(),
                    base=val[:, i].mean(),
                    gain=val[:, i].mean() - val[:, j].mean(),
                    **{h: v[i] for h, v in r.items()},
                )
            )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    idx, _ = labels(z)
    target = BITS[idx]
    n = len(target)
    direction = np.arange(36) % 6 - np.arange(36) // 6
    change = np.eye(3)[np.sign(direction) + 1]
    all_rows = np.ones(n, bool)
    hidden = screen(z)
    parity = np.diff(z["live"].reshape(n, 2, 5).sum(2), axis=1)[:, 0] == 0
    rows = []
    for s in ("strict", "teams", "maps"):
        v = gather(SET, z, s)
        q = gather(LONG, z, s)
        p = gather(PRICE, z, s)
        wide = (p["pair"] * complete(gather(GPU, z, s)["direct_edges"])).sum(1)
        angle = (p["pair"] * complete(gather(ANGLE, z, s)["full"][:, :, 1:3])).sum(1)
        risk = {k: a[:, 36:46] for k, a in v.items()}
        count = {k: a[:, :36] for k, a in v.items()}
        double = {k: a[:, 46:71] for k, a in v.items()}
        both = target[:, A[:25]] * target[:, B[:25]]
        loss(rows, z, frame, s, "set", {k: a[:, 73] for k, a in v.items()})
        loss(rows, z, frame, s, "nll", {k: a[:, 74] for k, a in v.items()})
        win = {k: a[:, 71] for k, a in v.items()}
        win.update({k: a[:, 71] for k, a in q.items()})
        win.update({k + "_count": a[:, 72] for k, a in q.items()})
        win.update(wide=wide, angle=angle, current=p["base"], count=v["joint"][:, 72])
        win["mixed"] = (win["joint"] + wide) * 0.5
        win["curve"] = np.mean([win[k] for k in ["h2", "h3", "joint", "h8", "h12"]], 0)
        np.testing.assert_allclose(
            count["joint"] @ direction, risk["joint"][:, 5:].sum(1) - risk["joint"][:, :5].sum(1), atol=4.0e-6
        )
        print(s, {k: round(((w - z["win"]) ** 2).mean(), 7) for k, w in win.items()}, flush=True)
        for tag, h in [("all", all_rows), ("hidden", hidden), ("parity", parity), ("active", ~hidden)]:

            def add(task, y, p, primary=("joint",), s=s, h=h, tag=tag):
                subset(rows, z, frame, s, h, tag, task, y, p, primary)

            add("win", z["win"], win, ("joint", "curve") if tag == "all" else ("joint",))
            add("count", np.eye(36)[IDS[idx]], count)
            add("gain", change[IDS[idx]], {k: a @ change for k, a in count.items()})
            add("person", target, risk)
            add("both", both, double)
            add("any", idx != 0, {k: 1 - v[:, 0] for k, v in count.items()})
    pd.DataFrame(rows).to_csv(OUT / "tantalitebridge.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
