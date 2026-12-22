"""Scapolite. Price the first killer's survival within each count outcome.

The existing count model assumes independent subsequent deaths
conditional on first casualty and seed. Under that same assumption,
calculate the joint distribution of remaining counts and a mark
for which side lost the first player to a firearm and whether that
killer also died. Another death can have any cause. This is broader
than a teammate trading the victim. Keep a fifth mark for no death
or a first loss without an opposing gun killer.

Train logistic prices on realized marks and counts in training
games. At test integrate over predicted marks and counts. Compare
a count-only price fitted separately and an independence control
with identical predicted margins. Development spectator use only.
"""

import numpy as np
import pandas as pd
from anorthitescore16 import labels, pathway
from axiniteprice16 import OUT, bootstrap, common, counts, data, development, prices, read
from citrinevalue16 import logistic, scale
from scapolitenet16 import SPLITS, path
from scipy.special import expit
from tourmaliniteprice16 import joint


def observed(z):
    y = labels(z)
    victim = y["first"].argmax(1)
    mark = np.where(y["gun"], 1 + 2 * (victim // 5 != z["side"]) + y["loss"], 0)
    state = counts(z["ten_live"], z["ten_y"][..., 2].astype(float), z["side"]).argmax(1)
    return state, mark


def marked(z, p):
    n = p.shape[1]
    live = z["ten_live"]
    side = z["side"]
    victim = np.arange(10)[None, :]
    lost = (victim // 5 != side[:, None]).astype(int)
    law = np.zeros((n, 36, 5))
    null = counts(live, np.zeros((n, 10)), side)
    size = live.repeat(10, 0)
    who = side.repeat(10)
    for seed in p:
        first = seed[:, :10]
        later = seed[:, 11:111].reshape(n, 10, 10)
        shooter = seed[:, 352:412].reshape(n, 10, 6)
        base = counts(size, later.reshape(-1, 10), who).reshape(n, 10, 36)
        law[:, :, 0] += seed[:, 10, None] * null + np.einsum("nv,nvc->nc", first * shooter[:, :, 5], base)
        gone = np.zeros_like(base)
        for j in range(5):
            ix = (1 - victim[0] // 5) * 5 + j
            d = later.copy()
            d[:, victim[0], ix] = 1
            state = counts(size, d.reshape(-1, 10), who).reshape(n, 10, 36)
            prob = later[:, victim[0], ix] * shooter[:, :, j]
            gone += state * prob[:, :, None]
        stay = base * (1 - shooter[:, :, 5:]) - gone
        assert stay.min() > -2.0e-6
        for part in (0, 1):
            wt = first * (lost == part)
            law[:, :, 1 + 2 * part] += np.einsum("nv,nvc->nc", wt, stay)
            law[:, :, 2 + 2 * part] += np.einsum("nv,nvc->nc", wt, gone)
    law = law.clip(0) / len(p)
    np.testing.assert_allclose(law.sum(2), joint(z, p)[0], atol=3e-6)
    np.testing.assert_allclose(law[:, :, [2, 4]].sum((1, 2)), pathway(p[:, :, :412])["loss"], atol=2.0e-6)
    return law


def conversion(z, s, x):
    u, v = np.indices((6, 6)).reshape(2, -1)
    table = 2 * np.c_[
        u, v, u - v, (u - v) / (u + v + 1), np.log((u + 0.4) / (v + 0.4)), u == 0, v == 0, u == 1, v == 1
    ].astype("f")
    flag = np.eye(5, dtype="f")[:, 1:]
    state, mark = observed(z)
    y = z["win"].astype("f")
    out = np.zeros((len(y), 36, 5))
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        b = scale(x, tr)(x)
        d = b.shape[1]
        w = logistic(np.c_[b[tr], table[state[tr]], flag[mark[tr]]], y[tr])
        out[te] = expit(
            (b[te] @ w[:d])[:, None, None] + (table @ w[d : d + 9])[None, :, None] + (flag @ w[d + 9 :])[None, None]
        )
    return out


def independent(q):
    return q.sum(2, keepdims=True) * q.sum(1, keepdims=True)


def main():
    z = data()
    x = common(z)
    y = z["win"].astype(float)
    state, mark = observed(z)
    order = np.lexsort((np.arange(len(y)), z["tick"], z["r"]))
    first = order[np.r_[True, np.diff(z["r"][order]) != 0]]
    groups = dict(all=np.arange(len(y)), first=first)
    stats = {k: bootstrap(development()[0], z["r"][ix]) for k, ix in groups.items()}
    rows = []
    truth = np.eye(180)[state * 5 + mark]
    for s in SPLITS:
        direct, rate = prices(z, s, x)
        cost = conversion(z, s, x)
        q = marked(z, read(z, path(s, "coupled")))
        product = independent(q)

        def apply(q, cost=cost):
            return (q * cost).sum((1, 2))

        trial = apply(q)
        refs = dict(count=rate(q.sum(2)), direct=direct, independent=apply(product))
        if s == "strict":
            for k in ("plain", "kill", "rival", "silent", "solo"):
                refs[k] = apply(marked(z, read(z, path(s, k))))
        for scope, ix in groups.items():
            for k, b in refs.items():
                a = (trial[ix] - y[ix]) ** 2
                e = (b[ix] - y[ix]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=k,
                        task="win",
                        n=len(ix),
                        mean=trial[ix].mean(),
                        rate=y[ix].mean(),
                        base=e.mean(),
                        score=a.mean(),
                        **stats[scope](e - a),
                    )
                )
            a, b = [((v.reshape(len(y), 180)[ix] - truth[ix]) ** 2).sum(1) for v in (q, product)]
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    ref="independent",
                    task="joint",
                    n=len(ix),
                    base=b.mean(),
                    score=a.mean(),
                    **stats[scope](b - a),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scapoliteconvert.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and ref=='count'").to_string(index=False))


if __name__ == "__main__":
    main()
