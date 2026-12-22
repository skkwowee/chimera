"""Allanite. Score four-way survival for simultaneous opposing pairs.

Primary comparison is the active-pair auxiliary versus the old joint
model at Piedmontite's strongest line. Also test a fixed one-unit
log penalty per surviving exposed pair. Collapse opposite directions
of each active pair, score every pair then average per clock. Separate
sets involving four distinct players from lines sharing a player.
Always keep all 13,875 clocks in the full set and round evaluations.
Win conversion uses unchanged Willowfin coefficients fitted on training
loss counts with a matched direct forecast. All analyses are exploratory
on development only. Resample fixed predictions by series.
"""

import numpy as np
import pandas as pd
import piedmontitevalue16 as v
from allanitenet16 import MAIN, OUT, REV, SPLIT, START, TEST, K, V, align, lines, old, path, summary, truth
from piedmontitepair16 import select


def bank():
    z = v.setup()
    v.opportunities(z)
    t = z["t"]
    with np.load(START) as f:
        a = align(t)
        label = truth(a, f)
        target = f["duel"][:, REV]
    z["labels"] = label
    z["hit_y"] = np.stack([target <= 48, (target > 48) & (target <= 128)], 2)
    z["reply_y"] = np.eye(3)[label["lag"]][:, :, :2]
    z["mask"] = lines(a, "active").astype(bool)
    r, i, j, _, _ = select(z)
    idx = np.where(i < 5, i * 5 + j % 5, j * 5 + i % 5)
    best = np.zeros_like(z["mask"])
    best[r, idx] = True
    assert not (best & ~z["mask"]).any()
    z["peak"] = best
    return z


def groups(z):
    t = z["t"]
    n = len(z["r"])
    mask = z["mask"]
    degree = mask.sum(1)
    joint = mask.reshape(-1, 5, 5)
    incident = joint.sum(1)[:, None, :] + joint.sum(2)[:, :, None] - joint
    separate = (joint & (degree[:, None, None] > incident)).any((1, 2))
    r = np.flatnonzero(degree)
    first = r[v.first(z["r"][r], t["clock"][r], -r)]
    all_ = np.arange(n)
    return dict(
        all=all_,
        active=r,
        first=first,
        empty=all_[degree == 0],
        single=all_[degree == 1],
        shared=all_[(degree >= 2) & ~separate],
        separate=all_[separate],
        multiple=all_[degree >= 2],
        first_all=v.first(z["r"], t["clock"], -all_),
    )


def prices(z, s):
    t = z["t"]
    r = z["r"]
    direct = np.zeros(len(r))
    table = np.zeros((len(r), 36))
    label = v.counts(z["count"], z["loss"][:, :5].sum(1), z["loss"][:, 5:].sum(1))
    train, test = v.folds(z["d"], np.arange(len(z["d"])), "strict" if s == "clean" else s)
    a, b = v.splits(z["d"], t, s)
    for h, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & ~(z["overlap"][np.unique(ids[te])].max(0)[ids] > 0)
        u = tr[r]
        use = b[h]
        np.testing.assert_array_equal(u, a[h])
        np.testing.assert_array_equal(te[r], use)
        offset = v.offset(z, tr, False)
        x = v.intercept(np.c_[v.design(z["source"]["objective"], u), 0.45 * v.design(z["raw"], u)])
        w = v.fit(np.c_[x[u], label[u]], z["y"][u], 300, offset[u])
        direct[use] = v.expit(offset[use] + x[use] @ v.fit(x[u], z["y"][u], 300, offset[u]))
        table[use] = v.expit(
            (offset[use] + x[use] @ w[: x.shape[1]])[:, None] + v.count_grid(z["count"][use]) @ w[x.shape[1] :]
        )
    return table, direct


def read(z, s, key, where=path):
    t = z["t"]
    if key == "original":
        with np.load(old(s, "joint")) as f:
            p = summary(t, z["labels"], f["pred"])
    else:
        with np.load(where(s, key)) as f:
            p = dict(f)
    for c in ("r", "e"):
        np.testing.assert_array_equal(t[c], p[c])
    np.testing.assert_allclose(p["count"].sum(1), 1, atol=2e-6)
    return p


def pair_law(p):
    a, b, c = p["death"][:, V[:25]], p["death"][:, K[:25]], p["both"]
    law = np.stack([1 - a - b + c, a - c, b - c, c], 2)
    assert law.min() > -1e-6
    return law


def score(z, p, table, direct):
    loss = z["loss"]
    live = z["t"]["live"]
    y = np.eye(4)[(loss[:, V[:25]] + 2 * loss[:, K[:25]]).astype(int)]
    q = pair_law(p)
    err = ((q - y) ** 2).sum(2)
    count = np.eye(36)[(loss[:, :5].sum(1) + 6 * loss[:, 5:].sum(1)).astype(int)]
    win = (p["count"] * table).sum(1)

    def avg(x, mask):
        return (x * mask).sum(1) / mask.sum(1).clip(1)

    obs = z["y"]
    return dict(
        peak=avg(err, z["peak"]),
        lines=avg(err, z["mask"]),
        survive=avg(q[..., 0], z["peak"]),
        actual=avg(y[..., 0], z["peak"]),
        death=avg((p["death"] - loss) ** 2, live),
        sets=p["set_loss"],
        counts=((p["count"] - count) ** 2).sum(1),
        hit=((p["hit"] - z["hit_y"]) ** 2).sum((1, 2)),
        reply=((p["reply"] - z["reply_y"]) ** 2).sum((1, 2)),
        win=(win - obs) ** 2,
        direct=(direct - obs) ** 2,
        head=(p["head"] - obs) ** 2,
    )


def boot(z, ids):
    g, names = pd.factorize(z["d"].series.to_numpy()[z["r"][ids]])
    n = len(names)
    w = np.random.default_rng(1610).multinomial(n, np.ones(n) / n, 2000)
    denom = w @ np.bincount(g)

    def stat(delta):
        m = np.bincount(g, delta)
        low, high = np.quantile((w @ m) / denom, [0.025, 0.975])
        return dict(gain=delta.mean(), low=low, high=high, better=(m > 0).sum(), series=n)

    return stat


def study(name, main, tests, where, convert=prices):
    z = bank()
    masks = groups(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        rates = convert(z, s)
        base = score(z, read(z, s, "original"), *rates)
        for key in main + (tests if s == "strict" else ()):
            pred = score(z, read(z, s, key, where), *rates)
            if key == "joint":
                for c in pred:
                    np.testing.assert_allclose(base[c], pred[c], atol=1e-7)
                continue
            for group, i in masks.items():
                if key not in main and group not in ("active", "all", "multiple"):
                    continue
                for task, val in pred.items():
                    if task in ("survive", "actual", "peak", "lines") and group in ("empty", "all", "first_all"):
                        continue
                    old_ = base[task][i]
                    new = val[i]
                    rows.append(
                        dict(
                            split=s,
                            model=key,
                            scope=group,
                            task=task,
                            n=len(i),
                            score=new.mean(),
                            base=old_.mean(),
                            **stats[group](old_ - new),
                        )
                    )
                if key in main:
                    rows.append(
                        dict(
                            split=s,
                            model=key,
                            scope=group,
                            task="vs_direct",
                            n=len(i),
                            score=pred["win"][i].mean(),
                            base=pred["direct"][i].mean(),
                            **stats[group](pred["direct"][i] - pred["win"][i]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='active' and task=='peak'").to_string(index=False))


if __name__ == "__main__":
    study("allanitescore", MAIN, TEST, path)
