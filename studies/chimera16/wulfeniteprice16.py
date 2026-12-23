"""Wulfenite. Is plant information redundant with two-second casualties?
Fit win prices for each horizon on preplant training data. Integrate
over the learned joint forecast, or break the association between
plant and casualty margin without changing their marginals.
All probabilities below refer to the side of the missed shot.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import development, estimate, forms, g, law, load, m, read, roster
from wulfenitehorizon16 import FILE, REF, SPAN
from wulfenitescore16 import local, subsets


def prices(z, cv, x, delta, planted):
    no = np.zeros((len(x), 11))
    yes = np.zeros_like(no)
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    for tr, te in zip(*cv, strict=True):
        tx, st = m.transform(x, tr)
        coef = m.logistic(np.c_[tx, 4 * delta[tr], sign[tr] * planted[tr] * 4], z["win"][tr].astype(float), penalty=120)
        q = (st(x[te]) @ coef[:-2])[:, None] + 4 * coef[-2] * np.arange(-5, 6)
        no[te] = m.expit(q)
        yes[te] = m.expit(q + 4 * sign[te, None] * coef[-1])
    return no, yes


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    w = load(z)
    ix, lag, u = local(z, w)
    meta = d.iloc[u["r"]].reset_index(drop=True)
    core, _, _, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]][ix]
    delta = (b - a)[ix]
    ct = u["u"] >= 5
    i, j = np.indices((6, 6)).reshape(2, -1)
    rows = []
    with np.load(REF) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, ix], te[:, ix]
            mass = law(f[split + "_none"][ix], u) @ np.eye(11)[j - i + 5]
            ref = (mass * estimate(u, cv, x, delta)).sum(1)
            pred = dict(count=ref)
            for horizon in SPAN:
                s = str(horizon)
                p = arms[split + "_fight" + s].astype(float)
                p[ct] = p[ct, ::-1]
                assert (p <= mass + 1e-6).all()
                y = lag <= 64 * horizon
                no, yes = prices(u, cv, x, delta, y)

                def integrate(v, no=no, yes=yes, mass=mass):
                    return (no * mass + (yes - no) * v).sum(1)

                pred["joint" + s] = integrate(p)
                pred["ind" + s] = integrate(mass * p.sum(1, keepdims=True))
                if horizon == 10:
                    q = arms[split + "_base10"].astype(float)
                    q[ct] = q[ct, ::-1]
                    pred["plain"] = integrate(q)
                for scope, k in subsets(u).items():
                    rows.append(
                        dict(
                            panel="plant",
                            split=split,
                            scope=scope,
                            design=s,
                            n=len(k),
                            hits=y[k].sum(),
                            rate=y[k].mean(),
                            forecast=p[k].sum(1).mean(),
                            brier=((p[k].sum(1) - y[k]) ** 2).mean(),
                        )
                    )
            loss = {k: ((p - u["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, k in subsets(u).items():
                for a1, a2 in [("plain", "joint10")] + [
                    (one, "joint" + str(h)) for h in SPAN for one in ("count", "ind" + str(h))
                ]:
                    g.summarize(
                        rows, meta.iloc[k], "brier", split, scope, a1 + "_vs_" + a2, ["win"], loss[a1][k], loss[a2][k]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "wulfeniteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
