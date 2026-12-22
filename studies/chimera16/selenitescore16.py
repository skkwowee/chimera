"""Selenite. Compare residual, material, direct and tactical forecasts.

Evaluate exact +38 and broader +32 separately. Exact sample uses
a higher resolution trajectory. Earlier windows can be drawn from
the same fight, never under a different outer train/test assignment.
Interpreting selected slices requires allowance for repeated searches.
"""

import numpy as np
import pandas as pd
from rhenitescore16 import tasks, truth
from rotateroute16 import bootstrap
from scipy.special import expit
from selenitegear16 import MAIN, OUT, SPLITS, TEST, development, load, path


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[col], z[col])
        return tasks(f["pred"].astype(float)), expit(f["base"].astype(float))


def scopes(z):
    return dict(
        exact=z["exact"],
        broad=~z["exact"],
        quiet=z["quiet"],
        all=z["live"] & z["exact"][:, None],
        earlier=z["live"] & ~z["exact"][:, None],
    )


def stats(z):
    d = development()[0]
    return {k: bootstrap(d, z["r"][np.where(v)[0]]) for k, v in scopes(z).items()}


def compare(rows, z, s, model, p, ref, q, y, stat):
    for scope, m in scopes(z).items():
        for name in ("win", "change") if m.ndim == 1 else ("fire", "hit", "safe", "loss", "trade"):
            if name not in q or name not in p:
                continue
            if ref == "winner" and name != "win":
                continue
            if scope == "earlier" and s != "strict":
                continue
            t = y[name][m]
            a = p[name][m]
            b = q[name][m]

            def cost(v, t=t):
                error = (v - t) ** 2
                return error.sum(1) if error.ndim == 2 else error

            base = cost(b)
            score = cost(a)
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task=name,
                    model=model,
                    ref=ref,
                    n=len(t),
                    expected=a.sum(),
                    observed=t.sum(),
                    base=base.mean(),
                    score=score.mean(),
                    **stat[scope](base - score),
                )
            )


def main():
    z = load()
    y = tasks(truth(z))
    stat = stats(z)
    rows = []
    for s in SPLITS:
        m, base = read(z, s, "correct")
        material = dict(win=base)
        neural, _ = read(z, s, "neural")
        compare(rows, z, s, "correct", m, "material", material, y, stat)
        compare(rows, z, s, "mix", dict(win=(neural["win"] + base) / 2), "material", material, y, stat)
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            q, b = read(z, s, k)
            np.testing.assert_array_equal(base, b)
            compare(rows, z, s, "correct", m, k, q, y, stat)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "selenitescore.csv", index=False, float_format="%.10f")
    print(df.query("ref=='material' and model=='correct'").to_string(index=False))


if __name__ == "__main__":
    main()
