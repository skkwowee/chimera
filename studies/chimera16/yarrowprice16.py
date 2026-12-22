"""Yarrow. Compare a refreshed winner model with a tactical update.

At +32 append team summaries of current health, posture, gunfire,
movement and potential encounters to Orchid direct controls. Retrain
at this decision. Fit prices for residual first-contact counts on
the same training rounds. Apply half this update using integrated
held forecasts. Primary uses Pivot and all fates. Check direction
and a signed turn toward the eventual opponent as extra groupings.
The original killer's low-cost helmet and weapon type inputs and
navigation are frozen at the kill. Compare with an unchanged earlier
Orchid Chain separately. Updates predict associations only.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import design, fit, intercept, observed, panel, predictors
from orchidvalue16 import read as dataset
from rubyscore16 import first
from scipy.special import expit
from yarrowscore16 import (
    MAIN,
    OUT,
    SPLITS,
    K,
    V,
    bearing,
    bootstrap,
    development,
    load,
    read,
    split,
    targets,
)
from yarrowscore16 import truth as correct


def feature(z, i, q):
    n = len(i)
    early, late, _ = split(q)
    mask = bearing(z, i)[:, :, None, :] == np.array([-1, 99, 1])[None, None, :, None]
    toward = (late * mask[:, :, :, None, :, None]).sum(2)
    q = np.stack([early, late.sum(2)], 2)
    c = toward.sum(3).reshape(n, 2, 5, 2, 7).sum(2)
    a = q.sum(4).reshape(n, 2, 5, 2, 2, 7).sum(2)
    same = z["i"][i] // 5
    row = np.arange(n)
    b = np.stack([a[row, same], a[row, 1 - same]], 1)
    assert b.shape == (n, 2, 2, 2, 7)
    turned = np.stack([c[row, same], c[row, 1 - same]], 1)
    return dict(
        turn=turned,
        plus=np.c_[b.reshape(n, -1), turned.reshape(n, -1)],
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


def update(z):
    x = z["x"][:, 1]
    n = len(x)
    h = z["i"] // 5
    r = np.arange(n)
    g = z["geom"][:, 1][:, V, K].reshape(n, 10, 5, 8)
    live = z["live"]
    v = np.linalg.norm(x[:, :, :2] - z["past"][:, 0, :, :2], axis=2)
    b = (
        np.concatenate(
            [g.max(2), x[:, :, 5:11], x[:, :, 14:15], v[:, :, None], z["history"].sum(2), z["packet"].any((2, 4))], 2
        )
        * live[:, :, None]
    )
    teams = b.reshape(n, 2, 5, -1)
    raw = np.concatenate([teams.sum(2), teams.max(2)], 2)
    return np.c_[z["plant"], raw[r, h], raw[r, 1 - h], b[r, z["i"]]]


def main(anchor=False):
    z, _ = load()
    t = targets(z)
    a = dataset()
    np.testing.assert_array_equal(a["kills"], z["kills"])
    raw, ctrl = predictors(a)
    observed_events = observed(a)
    extended = np.c_[ctrl, update(z)]
    truth = feature(z, np.arange(len(z["i"])), np.eye(283, dtype="f")[correct(z, t, np.arange(len(z["i"])))])
    d = development()[0]
    win = z["frame"].win.to_numpy(float)
    sign = a["sign"]
    won = np.where(sign > 0, win, 1 - win)
    rows = []
    for s in SPLITS:
        j, prior, _ = panel(a, *observed_events, raw, ctrl, s)
        bank = {}
        for key in MAIN + (("still", "quiet", "unsigned") if s == "strict" else ()):
            i, q, _ = read(z, s, key)
            np.testing.assert_array_equal(j[z["active"][j]], i)
            bank[key] = feature(z, i, q)
        current = np.full(len(i), np.nan)
        changes = {(k, name): np.zeros(len(i)) for k in truth for name in bank}
        for tr, te in zip(z["train"][s], z["test"][s], strict=True):
            use = tr & z["active"]
            test = te[i]
            if not test.any():
                continue
            m = intercept(design(extended, use))
            x = m[use]
            v = m[i[test]]
            coeff = fit(x, won[use], 180)
            p = expit(x @ coeff)
            q = expit(v @ coeff)
            current[test] = q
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
        assert np.isfinite(current).all()
        common = np.where(sign[i] > 0, current, 1 - current)
        chain = prior["chain"][z["active"][j]]
        if anchor:
            common, chain = chain, common
        result = {(k, name): (common + 0.5 * sign[i] * val).clip(0.001, 0.999) for (k, name), val in changes.items()}
        sel = np.arange(len(i))
        start = first(z["r"][i], z["tick"][i], -sel)
        count = z["live"][i].reshape(-1, 2, 5).sum(2)
        for scope, g in dict(tie=sel[count[:, 0] == count[:, 1]], first=start, all=sel).items():
            stat = bootstrap(d, z["r"][i[g]])
            for (k, name), model in result.items():
                if k in ("turn", "plus") and name == "direct":
                    continue
                cases = {("chain" if anchor else "current"): common}
                if k == "finish":
                    cases[("current" if anchor else "chain")] = chain
                if k != "total":
                    cases["total"] = result["total", name]
                if k == "finish":
                    cases["pool"] = result["pool", name]
                if name == "pivot" and k not in ("turn", "plus"):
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
    file = "yarrowchain.csv" if anchor else "yarrowprice.csv"
    table.to_csv(OUT / file, index=False, float_format="%.10f")
    print(
        table.query("scope=='all' and split=='strict' and model=='pivot' and ref in ['chain','current']").to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
