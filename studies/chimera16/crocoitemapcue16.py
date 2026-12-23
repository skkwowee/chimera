"""Opponent emissions in an approach window. Distances are proxies for proximity only."""

import numpy as np
import pandas as pd
from crocoitemapentry16 import at, development, events, g, m, plans, prepare, refresh, rotate, sample
from crocoitemapscore16 import cohort, inventory


def main():
    d, z = development()[0], sample()
    r, u, s, arms, y, _ = prepare(d, z)
    a = at(z, 16)
    peer = rotate(a[:, :, 5] > 0)
    i = np.arange(5, 10)[None, :]
    distance = np.linalg.norm(a[r, u, None, :3] - a[r[:, None], i, :3], axis=2)
    clear = refresh(z)[r[:, None], 1, u[:, None], i, 0]
    count = events(z)
    kit = inventory(z)
    index = np.searchsorted(np.flatnonzero(cohort(z)), r)
    carrier = kit[index, u, 0] > 0
    draw = kit[index, u, 12] == 3

    def design(mode):
        base = arms["full"]
        out = [base, carrier, draw]
        if mode == "carrier":
            return np.column_stack(out)
        src = peer[r, 5:] if mode == "wrong" else i
        for k in ("step", "shot", "take"):
            if mode == "no" + k:
                continue
            offset = -32 if mode == "old" else 0
            seen = count(k, offset - 16, offset + 16)[r[:, None], src] > 0
            reach = seen * np.exp(-distance / (800 if k == "step" else 1500))
            out.extend([seen.sum(1), reach.max(1), (reach * ~clear).max(1), (reach * clear).max(1)])
        return np.column_stack(out)

    xx = {k: design(k) for k in ("full", "carrier", "wrong", "old", "nostep", "noshot", "notake")}
    xx["base"] = arms["full"]
    n = len(z["r"])
    size = np.bincount(r, minlength=n)
    units = plans(z, size > 0)

    def agg(loss):
        return np.column_stack([np.bincount(r, weights=v, minlength=n) for v in loss.T]) / size.clip(1)[:, None]

    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        preds = {}
        for name, x in xx.items():
            if split != "strict" and name not in ("carrier", "full", "wrong"):
                continue
            p = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                h, t = tr[r], te[r]
                train, st = m.transform(x, h)
                p[t] = m.expit(st(x[t]) @ np.column_stack([m.logistic(train, w[h], penalty=65) for w in y.T]))
            preds[name] = p
        for scope, (rr, reduce) in units.items():
            err = {k: reduce(agg((p - y) ** 2)) for k, p in preds.items()}
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[rr].reset_index(drop=True),
                        "emission",
                        split,
                        scope,
                        k + "_vs_full",
                        ["t128", "t256"],
                        v,
                        err["full"],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemapcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
