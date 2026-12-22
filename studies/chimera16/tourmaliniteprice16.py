"""Tourmalinite. Compare site access and forecast progress at +32.

Same replay-only injury pauses for all comparisons. Train conversion
on observed counts and team totals of the site targets in training
games. At test, integrate the ten-player linked count law using the
predicted mean pressure. This plug-in uses no realized future values.
Compare a strong site conversion with no future pressure and a direct
logistic on the same present-time data. No attacker or victim change
enters as a held label. Intervals hold forecasts fixed and resample
series. All data development. Smaller Brier is better.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from jasperprice16 import bootstrap, counts, joint, read
from malachitebank16 import development
from malachitebank16 import load as old
from scipy.special import expit
from selenitenet16 import path as previous
from tourmalinitenet16 import MAIN, OUT, SPLITS, TEST, load, path, transfer


def bank():
    z = old()
    a = transfer(load())
    m = a["age"] == 32
    for k in ("r", "tick", "v", "ten_live", "ten_y"):
        np.testing.assert_array_equal(a[k][m], z[k])
    for k in ("train_maps_series", "test_maps_series"):
        z[k] = a[k][:, m]
    for k in ("go", "arrival", "active", "access"):
        z[k] = a[k][m]
    return z


def common(z):
    masks = team(z)
    hp, armor, gear = z["32_ten_x"][:, -1, :, 5:8].transpose(2, 0, 1)
    mat = np.stack([hp, armor, gear, gear >= 3200, hp <= 40, np.ones_like(hp)], 2)
    ledger = np.c_[z["32_public"], np.concatenate([(mat * m[:, :, None]).sum(1) for m in masks], 1)]
    w = z["access"][:, 2, :, :, 0]
    features = []
    for m in masks:
        each = w * m[:, :, None]
        features.extend([each.max(1), each.sum(1)])
    f = np.concatenate(features, 1)
    return np.c_[ledger, f, f * z["32_public"][:, 2:3]]


def team(z):
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    return z["ten_live"] & ally, z["ten_live"] & ~ally


def prices(z, s, design, keys=()):
    masks = team(z)
    i, j = np.indices((6, 6)).reshape(2, -1)
    table = np.c_[
        i, j, i - j, (i - j) / (i + j + 1), np.log((i + 0.4) / (j + 0.4)), i == 0, j == 0, i == 1, j == 1
    ].astype("f")
    alive = ~z["ten_y"][:, :, 2].astype(bool)
    state = 6 * (alive & masks[0]).sum(1) + (alive & masks[1]).sum(1)
    y = z["win"].astype("f")

    def total(p):
        return np.concatenate([(p[:, :, keys] * m[:, :, None]).sum(1) for m in masks], 1).astype("f")

    truth = total(z["go"])
    odds = np.zeros((len(y), 36))
    direct = np.zeros(len(y))
    effect = np.zeros_like(truth)
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        b = scale(design, tr)(design)
        d = b.shape[1]
        w = logistic(np.c_[b[tr], 2 * table[state[tr]], truth[tr]], y[tr])
        direct[te] = expit(b[te] @ logistic(b[tr], y[tr]))
        odds[te] = (b[te] @ w[:d])[:, None] + 2 * (table @ w[d : d + 9])[None]
        effect[te] = w[d + 9 :]

    def rate(q, p=None):
        add = 0 if p is None else (effect * total(p)).sum(1)[:, None]
        return (q * expit(odds + add)).sum(1)

    return direct, rate


def actors(p):
    return p[:, :, 112:].mean(0).reshape(-1, 10, 24)


def score(z, p, truth, rate, late):
    live = z["ten_live"]
    slot = np.arange(10)[None, :]
    rest = live & (slot != z["v"][:, None]) & (slot != z["ten_k"][:, None])
    q, r, _ = joint(z, p)

    def average(e, m=live):
        return (e * m).sum(1) / m.sum(1).clip(1)

    d = (r - z["ten_y"][:, :, 2]) ** 2
    out = dict(counts=((q - truth) ** 2).sum(1), death=average(d), other=average(d, rest), win=rate(q))
    if p.shape[-1] == 112:
        return out
    y = np.concatenate([z["ten_y"], z["go"]], 2)
    pred = actors(p)
    out["project"] = late(q, pred[:, :, 12:])
    err = (y - pred) ** 2
    for j, name in [
        (4, "fire"),
        (6, "damage"),
        (8, "safe"),
        (10, "trade"),
        (12, "hold32"),
        (13, "advance32"),
        (15, "hold"),
        (16, "advance"),
        (17, "withdraw"),
        (21, "other_site"),
        (22, "other_advance"),
    ]:
        out[name] = average(err[:, :, j])
        if j in (15, 16, 17):
            out[name + "_rest"] = average(err[:, :, j], rest)
    return out


def main():
    z = bank()
    design = common(z)
    truth = counts(z["ten_live"], z["ten_y"][:, :, 2].astype(float), z["side"])
    y = z["win"]
    stat = bootstrap(development()[0], z["r"])
    rows = []
    for s in SPLITS:
        direct, rate = prices(z, s, design)
        _, late = prices(z, s, design, (3, 4, 5, 9, 10, 11))
        p = read(z, path(s, "route"))
        q, _, _ = joint(z, p)
        pred = actors(p)[:, :, 12:]
        main = score(z, p, truth, rate, late)
        control = dict(
            selenite=score(z, read(z, previous(s, "marginal")), truth, rate, late),
            logistic=dict(win=direct),
            current=dict(project=main["win"]),
        )
        for key, keys in [
            ("fast", (0, 1, 2, 6, 7, 8)),
            ("focus", (3, 4, 5)),
            ("hold_only", (3, 9)),
            ("changes", (4, 5, 10, 11)),
        ]:
            control[key] = dict(project=prices(z, s, design, keys)[1](q, pred))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            if k == "direct":
                control[k] = dict(win=p[:, :, 111].mean(0))
                continue
            temp = score(z, p, truth, rate, late)
            if k in ("blank", "noaux"):
                temp = {
                    a: b
                    for a, b in temp.items()
                    if a in ("win", "death", "other", "counts", "fire", "damage", "safe", "trade")
                }
            control[k] = temp
        for k, d in control.items():
            for task, v in d.items():
                a = main[task]
                if task in ("win", "project"):
                    v = (v - y) ** 2
                    a = (a - y) ** 2
                rows.append(
                    dict(
                        split=s, task=task, model="route", ref=k, n=len(v), base=v.mean(), score=a.mean(), **stat(v - a)
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tourmaliniteprice.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and task=='win'").to_string(index=False))


if __name__ == "__main__":
    main()
