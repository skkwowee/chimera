"""Xenotime. Price the ten local races on training rounds.

Primary add half a residual correction for projected first
contacts to Orchid Chain. Group by killer team vs opposition,
timing, direction and seven fates. Each player contributes
their own first event. A common first hit can enter twice
from opposite perspectives. Do not assume independent trials.
Direct, Base and collapsed roles/clock comparisons use the same
weighting and splits. Development only.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import design, fit, intercept, observed, panel, predictors
from orchidvalue16 import read as dataset
from scipy.special import expit
from xenotimescore16 import MAIN, OUT, SPLITS, bootstrap, development, first, load, read, targets


def feature(z, i, q):
    n = len(i)
    a = q.sum(4).reshape(n, 2, 5, 2, 2, 7).sum(2)
    same = z["i"][i] // 5
    row = np.arange(n)
    b = np.stack([a[row, same], a[row, 1 - same]], 1)
    assert b.shape == (n, 2, 2, 2, 7)
    return dict(
        total=b.sum((2, 4)),
        clock=b.sum(4),
        pool=b.sum(2),
        finish=b,
        early=b[:, :, 0],
        late=b[:, :, 1],
        dealt=b[:, :, :, 0],
        received=b[:, :, :, 1],
        trade=b[..., 6],
        safe=b[..., 4],
        conversion=b[..., 2:].sum(-1),
    )


def main():
    z, _ = load()
    t = targets(z)
    a = dataset()
    np.testing.assert_array_equal(a["kills"], z["kills"])
    raw, ctrl = predictors(a)
    observed_events = observed(a)
    truth = feature(z, np.arange(len(z["i"])), np.eye(141, dtype="f")[t["code"]][..., :140].reshape(-1, 10, 2, 2, 5, 7))
    d = development()[0]
    win = z["frame"].win.to_numpy(float)
    sign = a["sign"]
    won = np.where(sign > 0, win, 1 - win)
    rows = []
    for s in SPLITS:
        j, prior, _ = panel(a, *observed_events, raw, ctrl, s)
        bank = {}
        for key in MAIN + (("still", "static", "substitute") if s == "strict" else ()):
            i, q, _ = read(z, s, key)
            np.testing.assert_array_equal(j, i)
            bank[key] = feature(z, i, q)
        changes = {(k, name): np.zeros(len(i)) for k in truth for name in bank}
        for tr, te in zip(z["train"][s], z["test"][s], strict=True):
            use = tr & z["active"]
            test = te[i]
            if not test.any():
                continue
            m = intercept(design(ctrl, use))
            x = m[use]
            v = m[i[test]]
            coeff = fit(x, won[use], 180)
            p = expit(x @ coeff)
            q = expit(v @ coeff)
            w = p * (1 - p)
            eye = np.eye(x.shape[1]) * 180
            eye[0, 0] = 0
            matrix = x.T @ (w[:, None] * x) + eye
            for k, law in truth.items():
                y = law[use].reshape(len(x), -1).astype(float)
                scale = y.std(0).clip(0.08)
                y /= scale
                beta = np.linalg.solve(matrix, x.T @ (w[:, None] * y))
                resid = y - x @ beta
                price = np.linalg.solve(
                    resid.T @ (w[:, None] * resid) + 100 * np.eye(y.shape[1]), resid.T @ (won[use] - p)
                )
                for name, est in bank.items():
                    forecast = est[k][test].reshape(len(v), -1) / scale
                    changes[k, name][test] = q * (1 - q) * ((forecast - v @ beta) @ price)
        common = prior["chain"]
        result = {(k, name): (common + 0.5 * sign[i] * val).clip(0.001, 0.999) for (k, name), val in changes.items()}
        sel = np.arange(len(i))
        start = first(z["r"][i], z["tick"][i], -sel)
        count = z["live"][i].reshape(-1, 2, 5).sum(2)
        for scope, g in dict(tie=sel[count[:, 0] == count[:, 1]], first=start, all=sel).items():
            stat = bootstrap(d, z["r"][i[g]])
            for (k, name), model in result.items():
                cases = {"chain": common}
                if k != "total":
                    cases["total"] = result["total", name]
                if k == "finish":
                    cases["pool"] = result["pool", name]
                if name == "react":
                    cases["direct"] = result[k, "direct"]
                for ref, p in cases.items():
                    a1 = (win[i[g]] - p[g]) ** 2
                    b1 = (win[i[g]] - model[g]) ** 2
                    rows.append(
                        dict(
                            scope=scope,
                            split=s,
                            ref=ref,
                            law=k,
                            model=name,
                            n=len(g),
                            base=a1.mean(),
                            score=b1.mean(),
                            **stat(a1 - b1),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "xenotimeprice.csv", index=False, float_format="%.10f")
    print(table.query("scope=='all' and split=='strict' and model=='react' and ref=='chain'").to_string(index=False))


if __name__ == "__main__":
    main()
