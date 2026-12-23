"""Residual odds from predicted changes in sight, hits and survival
among initially screened teammates. Preserve the same direct risk set."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteclearancelead16 import FILE, development, g, sample
from crocoitecontestvalue16 import OUT, context, m, read, score, units


def main():
    z = sample()
    d = development()[0]
    a = read()
    s, h, u = [a[k] for k in ("s", "h", "u")]
    _, x, y, plan = context(z, d, s, h, u)
    rows = []
    with np.load(FILE) as f:
        r, p, v, target, ok = [f[k] for k in ("r", "p", "v", "y", "ok")]
        np.testing.assert_array_equal(s[r], f["s"])
        ids, rid = np.unique(z["r"][s], return_inverse=True)
        present = np.bincount(r, minlength=len(s)) > 0
        plan = units(dict(r=ids), rid, dict(all=h >= 0, eligible=present, onset=h == 0))
        sign = np.where(u < 5, 1.0, -1.0)

        def pool(mat):
            return (
                np.column_stack([np.bincount(r, weights=mat[:, k], minlength=len(s)) for k in (0, 1, 6, 7, 8)])
                * sign[:, None]
            )

        truth = pool(target)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {mode: pool(f[split + "_" + mode]) for mode in ("forward", "reverse", "zero", "wrong")}
            intercept = np.zeros(len(s))
            expected = np.zeros_like(truth)
            slope = np.zeros_like(truth)
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                xt = st(x[test])
                intercept[test] = xt @ m.logistic(xx, y[train], penalty=120)
                expected[test] = xt @ np.linalg.solve(xx.T @ xx + np.eye(xx.shape[1]), xx.T @ truth[train])
                slope[test] = 4 * m.logistic(np.c_[xx, 4 * truth[train]], y[train], penalty=120)[-5:]
            for label, cols in (("all", slice(None)), ("line", slice(0, 2)), ("combat", slice(2, None))):
                pred = dict(direct=m.expit(intercept))
                for mode, prob in bank.items():
                    shift = ((prob - expected) * slope)[:, cols].sum(1) * present
                    pred[mode] = m.expit(intercept + shift)
                score(
                    rows,
                    d,
                    plan,
                    split,
                    label,
                    {k: ((w - y) ** 2)[:, None] for k, w in pred.items()},
                    ["win"],
                    "forward",
                )
            if split == "strict":
                prob = f["strict_forward"][:, 1]
                j = first(z, s[r], h[r], p, prob, p >= 0, 0.30)
                events = target[j]
                for scope, mask in dict(
                    early_only=ok[j] & (events[:, 0] > 0) & (events[:, 1] == 0),
                    both=(events[:, 0] > 0) & (events[:, 1] > 0),
                    later=(events[:, 0] == 0) & (events[:, 1] > 0),
                    lost=~ok[j],
                    neither=ok[j] & (events[:, 0] == 0) & (events[:, 1] == 0),
                ).items():
                    b = j[mask]
                    rows.append(
                        dict(
                            panel="calls",
                            scope=scope,
                            n=len(b),
                            hit=target[b, 6].sum(),
                            trade=target[b, 7].sum(),
                            dead=target[b, 8].sum(),
                            won=(y[r[b]] == (p[b] < 5)).sum(),
                        )
                    )
                    for k in b[:2]:
                        print(
                            scope,
                            d.iloc[z["r"][s[r[k]]]][["demo", "round"]].tolist(),
                            z["t"][s[r[k]]] + h[r[k]],
                            p[k],
                            v[k],
                            prob[k],
                            target[k],
                            ok[k],
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
