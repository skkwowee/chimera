"""Reconcile ten personal exchange forecasts with one race between all pairs.

Each player suggests a rate for a directed hit. Convert the player's
probability of no damage to an integrated rate and divide that rate
among opponents and directions. Reconcile both endpoints by geometric,
arithmetic or minimum pooling. Treat these rates as constant within the
three-second window. This yields analytic estimates of the first
round-wide hit and the probability a pair is first for both endpoints.
The shared-clock assumption is testable and is not a gameplay claim.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development
from prismboard16 import BACK, labels, load
from prismfit16 import SPLITS, held, predict


def distribute(z, a, m):
    use = a["use"]
    pos = np.cumsum(use) - 1
    rows = pos[z["row"][m]]
    slot = z["owner"][m]
    n = use.sum()

    def matrix(v):
        out = np.zeros((n, 10, 5))
        out[rows, slot] = v
        return out.reshape(n, 50)

    prob = predict(a)
    hazard = -np.log(prob[:, -1])
    adj = hazard / a["hit"].clip(min=1e-20)
    outgoing = matrix(prob[:, :5] * adj[:, None])
    incoming = matrix(prob[:, 5:10] * adj[:, None])[:, BACK]
    return rows, slot, outgoing, incoming


def incidence(x):
    return -np.expm1(-x) / x.clip(min=1e-30)


def reconcile(rate, rows, slot):
    link = rate + rate[:, BACK]
    own = link.reshape(-1, 10, 5).sum(2)
    # A pair beats every edge incident to either player. Subtract
    # its shared clock once to avoid counting it twice.
    total = own[:, I] + own[:, J] - link
    reciprocal = (link * incidence(total))[:, :25]
    assert (reciprocal.reshape(-1, 5, 5).sum(1) <= 1 + 1e-7).all()
    assert (reciprocal.reshape(-1, 5, 5).sum(2) <= 1 + 1e-7).all()
    mass = rate.sum(1)
    opening = np.c_[rate * incidence(mass)[:, None], np.exp(-mass)]
    outcome = np.concatenate([rate.reshape(-1, 10, 5), rate[:, BACK].reshape(-1, 10, 5)], axis=2)
    personal = np.c_[outcome[rows, slot] * incidence(own[rows, slot])[:, None], np.exp(-own[rows, slot])]
    for p in [personal, opening]:
        np.testing.assert_allclose(p.sum(1), 1)
    return opening, reciprocal, personal


def baseline(split, r):
    with np.load(OUT / f"prismmatch-{split}-scores-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        return dict(f)


def run(split, z, d):
    a, m = held(split, z)
    u = a["use"]
    r = z["r"][u]
    rows, slot, left, right = distribute(z, a, m)
    match = baseline(split, r)
    actual = labels(z)[m]
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"][u])
        truth = np.c_[f["y"][u], f["first"][u] > 192]

    def loss(p, y):
        return ((p - y) ** 2).sum(1)

    out = dict(
        person=dict(local=loss(predict(a), actual)),
        pair=dict(joint=loss(match["joint_prob"], match["y"])),
        edge={},
        none=dict(joint=(match["joint_empty"] - truth[:, -1]) ** 2),
    )
    if split == "strict":
        with np.load(OUT / "edgejoint-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            out["edge"]["direct"] = loss(f["full"], truth)
            out["none"]["direct"] = (f["full"][:, 50] - truth[:, 50]) ** 2
    models = dict(
        geo=np.sqrt(left * right), min=np.minimum(left, right), mean=(left + right) / 2, shooter=left, victim=right
    )
    bank = {}
    for name, rate in models.items():
        opening, paired, individual = reconcile(rate, rows, slot)
        out["person"][name] = loss(individual, actual)
        out["edge"][name] = loss(opening, truth)
        out["none"][name] = (opening[:, 50] - truth[:, 50]) ** 2
        out["pair"][name] = loss(paired, match["y"])
        if name == "geo":
            bank.update(geo=opening, reciprocal=paired, personal=individual)
    bank["truth"] = truth
    np.savez(OUT / f"prismflow-{split}-local.npz", r=r, **bank)
    records = []
    for task, forecasts in out.items():
        fr = d.iloc[r[rows] if task == "person" else r]
        w = np.ones(len(fr)) / len(fr)
        for ref, b in forecasts.items():
            if ref == "geo":
                continue
            e = forecasts["geo"]
            records.append(
                dict(
                    split=split,
                    task=task,
                    ref=ref,
                    model="geo",
                    n=len(fr),
                    base=w @ b,
                    score=w @ e,
                    gain=w @ (b - e),
                    **compare(fr, b - e, w),
                )
            )
    return records


def main():
    z = load()
    d = development()[0]
    df = pd.DataFrame([v for split in SPLITS for v in run(split, z, d)])
    df.to_csv(OUT / "prismflow.csv", index=False)
    print(
        df.query("split=='strict' and task!='none'")[
            ["task", "ref", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
