"""Ferberite. Two-sided first events and combinations of outcomes.

The first lethal pair and the set of four kill roles are separate
targets. Compare staged forecasts against direct. A first event
can involve any two opponents. Other includes every pair without
the original killer. Score every reading before taking the first
within each subset. Direction refers to which team deals damage
or kills. Overlapping clocks, development only. Intervals use
fixed predictions and whole-series resampling.
"""

import numpy as np
import pandas as pd
from ferberiteduel16 import DST, OUT, SRC, development, labels, read, times
from ferberiteduel16 import FILE as DUEL
from ferberiteroles16 import BITS, roles, targets
from ferberiteroles16 import FILE as ROLES
from hausmannitescore16 import FILE as OLD
from hausmannitescore16 import STEP, assess_one, decode, gather


def slices(z, t):
    h = z["dt"] == t
    yield "tick" + str(t), h
    if t != 16:
        return
    ally = z["state"][:, :, 5] > 0
    count = ally.sum(1) - z["live"].sum(1)
    yield "many", h & (count > 1) & (z["live"].sum(1) > 1)
    yield "blocked", h & z["blocked"]
    yield "clear", h & ~z["blocked"]
    yield "even", h & (count == z["live"].sum(1))


def collapse(z, p):
    index = roles(z)
    outcome = np.stack([(p[:, :50] * (index == i)).sum(1) for i in range(4)], 1)

    def person(key):
        return np.c_[p[:, :50] @ np.eye(10)[key], p[:, 50]]

    return dict(
        pair=p,
        actor=person(SRC),
        victim=person(DST),
        role=np.c_[outcome, p[:, 50]],
        direction=np.c_[outcome[:, :2].sum(1), outcome[:, 2:].sum(1), p[:, 50]],
        other=outcome[:, 1] + outcome[:, 3],
        present=1 - p[:, 50],
    )


def simplify(a):
    q = a[:, :16]
    v = q @ BITS
    delta = BITS[:, 2] + BITS[:, 3] - BITS[:, 0] - BITS[:, 1]
    return dict(
        joint=q,
        traded=v[:, 0],
        ally_loss=v[:, 1],
        double=v[:, 2],
        ally_kill=v[:, 3],
        both=q @ ((BITS[:, 0] + BITS[:, 1] > 0) & (BITS[:, 2] + BITS[:, 3] > 0)),
        balance=q @ np.eye(5)[(delta + 2).astype(int)],
        present=1 - q[:, 0],
    )


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    lag = times(z)
    y = labels(lag)
    idx, _, _ = targets(z, lag)
    actual = simplify(np.eye(16)[idx])
    rows = []
    for s in ("strict", "teams", "maps"):
        q = gather(DUEL, z, s)
        laws = gather(ROLES, z, s)
        old = gather(OLD, z, s)
        pred = {k: simplify(p) for k, p in laws.items()}
        for j, event in enumerate(("hit", "death")):
            fields = {k: collapse(z, p[:, j]) for k, p in q.items()}
            for task, b in collapse(z, y[:, j]).items():
                v = {k: w[task] for k, w in fields.items()}
                if j == 1 and task == "role":
                    v.update({k + "_law": w[:, 16:] for k, w in laws.items() if w.shape[1] > 16})
                for t in STEP:
                    if t != 16 and s != "strict":
                        continue
                    for tag, m in slices(z, t):
                        if tag != "tick16" and task not in ("pair", "role", "other"):
                            continue
                        cmp = {
                            k: r
                            for k, r in v.items()
                            if tag == "tick16" or k in ("stage", "direct", "frozen", "wrong", "mute", "stage_law")
                        }
                        assess_one(rows, z, frame, s, m, tag, event + "_" + task, b, cmp, "stage")
        for task, b in actual.items():
            v = {k: w[task] for k, w in pred.items()}
            if task in ("traded", "double"):
                v.update({k + "_old": decode(old[k])[task] for k in ("stage", "direct")})
            if task == "present":
                v.update({k + "_pair": 1 - q[k][:, 1, 50] for k in ("stage", "direct")})
            for t in STEP:
                if t != 16 and s != "strict":
                    continue
                for tag, m in slices(z, t):
                    if tag != "tick16" and task not in ("joint", "balance", "both"):
                        continue
                    cmp = {
                        k: r
                        for k, r in v.items()
                        if tag == "tick16" or k in ("stage", "direct", "multi", "random", "alone")
                    }
                    assess_one(rows, z, frame, s, m, tag, "set_" + task, b, cmp, "stage")
        print(s, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "ferberitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
