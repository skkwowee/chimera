"""Crocoite. Does forecasting the injury sequence improve round odds?
All prices use the focal player's side. Train on actual casualty
margin and the two first-damage bins. At evaluation, couple the
forecast damage clocks to team casualty counts via the focal-side
death set. This approximates opponent losses as independent of the
identities of lost teammates given focal-side count.
"""

import numpy as np
import pandas as pd
from crocoitenet16 import SETS
from crocoitescore16 import FILE, LAW, development, g, labels, local, m, read, scopes, separate
from mimetitefocus16 import forms, load, roster
from mimetiteseed16 import FILE as REF


def ingredients(z, bank):
    w = load(z)
    core, _, _, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    ix = bank["ix"]
    sign = np.where(z["u"][ix] // 5 == bank["player"] // 5, 1.0, -1.0)
    y = np.where(sign > 0, z["win"][ix], 1.0 - z["win"][ix])
    return x[ix] * sign[:, None], y, (b - a)[ix] * sign


def coupling(f, split, data):
    ix, u, h = [data[k] for k in ("ix", "player", "helper")]
    side = u // 5
    probs = f[split][ix].astype(float)
    with np.load(REF) as ref:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], ref[k])
        counts = ref[split + "_none"][ix].astype(float).reshape(-1, 6, 6)
    counts[side == 1] = counts[side == 1].transpose(0, 2, 1)
    v = probs[:, :64].reshape(-1, 2, 32)[np.arange(len(ix)), side]
    state = 2 * SETS[:, u % 5].T + SETS[:, h % 5].T
    n = np.eye(6)[SETS.sum(1)]
    joint = np.stack([(v * (state == j)) @ n for j in range(4)], 2)
    partial = joint / joint.sum(2, keepdims=True).clip(1e-20)
    mass = (counts[:, :, :, None] * partial[:, :, None, :]).reshape(-1, 36, 4)
    i, j = np.indices((6, 6)).reshape(2, -1)
    out = np.einsum("nbk,bm->nmk", mass, np.eye(11)[5 + j - i])
    np.testing.assert_allclose(out.sum((1, 2)), 1, atol=2e-6)
    return out


def predict(cv, x, y, delta, target, features, mass):
    scores = {k: np.zeros(len(y)) for k in mass}
    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(x, tr)
        design = np.c_[base, 4 * delta[tr], features[target[tr]]]
        coef = m.logistic(design, y[tr], penalty=120)
        n = base.shape[1]
        p = m.expit(
            (st(x[te]) @ coef[:n])[:, None, None]
            + 4 * coef[n] * np.arange(-5, 6)[None, :, None]
            + (features @ coef[n + 1 :])[None, None, :]
        )
        for key, v in mass.items():
            scores[key][te] = (p * v[te]).sum((1, 2))
    return scores


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    target = labels(z, bank)[0]
    x, y, delta = ingredients(z, bank)
    a, h = np.indices((3, 3)).reshape(2, -1)
    simple = np.c_[a > 0, h > 0].astype(float)
    timing = np.c_[simple, a == 1, h == 1, (a == 2) & (h == 1), (a == 1) & (h == 2)]
    rows = []
    with np.load(LAW) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            joint = coupling(f, split, bank)
            mass = joint.sum(2, keepdims=True)
            p = bank[split + "_full"]
            actual = joint @ bank[split + "_conditional"]
            np.testing.assert_allclose(actual.sum(1), p, atol=2e-6)
            arms = dict(
                link=actual,
                free=mass * p[:, None],
                direct=mass * bank[split + "_direct"][:, None],
                separate=mass * separate(p)[:, None],
            )
            scores = predict(cv, x, y, delta, target, simple * 0, dict(count=actual))
            scores.update(predict(cv, x, y, delta, target, simple, dict(binary=actual)))
            scores.update(predict(cv, x, y, delta, target, timing, arms))
            loss = {k: ((v - y) ** 2)[:, None] for k, v in scores.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()})
            for scope, i in scopes(b, bank).items():
                for name in loss:
                    if name != "link":
                        g.summarize(
                            rows,
                            meta.iloc[i],
                            "brier",
                            split,
                            scope,
                            name + "_vs_link",
                            ["win"],
                            loss[name][i],
                            loss["link"][i],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
