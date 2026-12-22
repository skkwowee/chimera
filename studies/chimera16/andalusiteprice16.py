"""Andalusite. What is retained when a side loses a player?

At each injury age forecast the two-second counts, the expected
relative material inside each count state and a signed surviving
return. For each seed and hypothetical first casualty, propagate
two statistics per side through five slots. They are the probability
of each roster size and the integral of the surviving players' value
at that size. Combining sides and mixing over first casualties gives
a conditional mean logit increment. Apply sigmoid to this mean, an
approximation to integrating nonlinear win probabilities.

Training regressions alone get actual counts and retained identities.
The return flag means a teammate of the first gun victim killed that
shooter later and survived. Forecast both sides' probabilities, spread
them proportionally over states with two-sided casualties and a living
trader, reserving capacity for the other side. This is a plug-in for
a conditional probability, not a full joint event model. Survival uses
current items and position. No pickup or movement is assumed. Spectator
development only. Fit separately by age and keep series grouped for
uncertainty at fixed predictions.
"""

import numpy as np
import pandas as pd
from andalusitescore16 import OUT, SPLITS, bootstrap, development, get, joint, load, marginal, outcomes
from axiniteprice16 import data
from citrinevalue16 import logistic, scale
from ilmeniteten16 import indices
from scipy.special import expit
from selenitegear16 import transfer
from tourmaliniteprice16 import common, prices, team

U, V = np.indices((6, 6)).reshape(2, 36)
TABLE = 2 * np.c_[
    U, V, U - V, (U - V) / (U + V + 1), np.log((U + 0.4) / (V + 0.4)), U == 0, V == 0, U == 1, V == 1
].astype("f")


def subset(z, m):
    keys = ("r", "v", "tick", "age", "win", "ten_live", "side", "data", "access", "ten_y", "go", "ten_death", "frag")
    t = {k: z[k][m] for k in keys}
    for k, v in z.items():
        if k.startswith(("train_", "test_")):
            t[k] = v[:, m]
    t["32_public"] = t["data"][:, 0, -3:].astype(float)
    t["32_ten_x"] = np.pad(t["data"][:, None, :, :3], ((0, 0), (0, 0), (0, 0), (5, 0)))
    return t


def material(z):
    hp, armor, gear = z["data"][:, :, :3].transpose(2, 0, 1)
    approach = z["access"][:, 2, :, :, 0]
    u = np.stack([hp / 100, armor / 100, gear / 4000, gear >= 3200, hp <= 40, approach[:, :, 0], approach[:, :, 1]], 2)
    arms = []
    for m in team(z):
        mean = (m[:, :, None] * u).sum(1) / m.sum(1)[:, None]
        arms.append((u - mean[:, None]) * m[:, :, None])
    return 2 * np.concatenate(arms, 2).astype("f")


def recurrence(z, p, w):
    # w is the fitted logit credit for retaining one specific player.
    sides = z["side"]
    n = len(sides)
    live = z["ten_live"]
    out = np.zeros((n, 36, w.shape[-1]))
    assert np.max(np.abs(w.sum(1))) < 1.0e-4
    for seed in p:
        stay = (1 - seed[:, 11:111].reshape(n, 10, 10)) * live[:, None]
        states = []
        for offset in (0, 5):
            f = np.zeros((n, 10, 6))
            f[:, :, 0] = 1
            h = np.zeros((n, 10, 6, w.shape[-1]))
            for slot in range(offset, offset + 5):
                a = stay[:, :, slot, None]
                inc = f * a
                val = h * a[..., None] + inc[..., None] * w[:, None, slot, None, :]
                h *= 1 - a[..., None]
                h[:, :, 1:] += val[:, :, :-1]
                f -= inc
                f[:, :, 1:] += inc[:, :, :-1]
            states.append((f, h))
        (f, h), (g, l) = states
        rate = seed[:, :10, None, None]
        v = np.einsum("nijk,nil->njlk", h * rate, g) + np.einsum("nij,nilk->njlk", f, l * rate)
        v[sides == 1] = v[sides == 1].swapaxes(1, 2)
        out += v.reshape(out.shape)
    # No casualties retain the whole roster, which has zero centered value.
    return out / len(p)


def spread(z, q, safe):
    a, b = team(z)
    eligible = (a.sum(1)[:, None] > U) & (b.sum(1)[:, None] > V)
    raw = []
    for m, u in ((a, U), (b, V)):
        ok = eligible & (u > 0)
        total = (safe * m).sum(1)
        raw.append(ok * np.minimum(1, total / (ok * q).sum(1).clip(1.0e-10))[:, None])
    return (raw[0] - raw[1]) / np.maximum(1, raw[0] + raw[1])


def price(z, s, o):
    x = common(z)
    y = z["win"].astype("f")
    a, b = team(z)
    alive = ~z["ten_y"][:, :, 2].astype(bool)
    state = 6 * (a & alive).sum(1) + (b & alive).sum(1)
    p = o["prior"]
    q, d, _ = joint(z, p)
    direct, roll = prices(z, s, x)
    u = material(z)
    t = marginal(outcomes(z))[:, :10] * alive
    margin = (t * a).sum(1) - (t * b).sum(1)
    obs = (u * alive[:, :, None]).sum(1)
    design = np.c_[TABLE[state], obs, 2 * margin].astype("f")
    base = np.zeros_like(q)
    credit = np.zeros_like(a, dtype=float)
    boost = np.zeros(len(y))
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        x0 = scale(x, tr)(x)
        j = x0.shape[1]
        w = logistic(np.c_[x0[tr], design[tr]], y[tr])
        base[te] = (x0[te] @ w[:j])[:, None] + (TABLE @ w[j : j + 9])[None]
        credit[te] = u[te] @ w[j + 9 : -1]
        boost[te] = 2 * w[-1]
    ix = indices(z["ten_live"])
    val = np.stack([credit, credit[np.arange(len(y))[:, None], ix]], 2)
    val *= z["ten_live"][:, :, None]
    est = recurrence(z, p, val)
    np.testing.assert_allclose(est.sum(1), ((z["ten_live"] - d)[:, :, None] * val).sum(1), atol=2.0e-6)
    shift = est / q.clip(1.0e-11)[:, :, None]
    delta = spread(z, q, o["safe"]) * boost[:, None]

    def rate(add):
        return (q * expit(base + add)).sum(1)

    return dict(
        full=rate(shift[:, :, 0] + delta),
        roster=rate(shift[:, :, 0]),
        wrong=rate(shift[:, :, 1] + delta),
        exchange=rate(delta),
        fixed=rate(0),
        average=rate(est.sum(1)[:, :1] + delta),
        counts=roll(q),
        direct=direct,
        head=o["direct"],
    )


def main():
    z = transfer(load())
    check = subset(z, z["age"] == 32)
    np.testing.assert_allclose(common(check), common(data()), atol=1.0e-4)
    d = development()[0]
    rows = []
    for s in SPLITS:
        raw = get(z, s, "fresh")
        for age in (0, 16, 32):
            m = z["age"] == age
            t = subset(z, m)
            o = {k: (v[:, m] if k == "prior" else v[m]) for k, v in raw.items() if k in ("prior", "safe", "direct")}
            rates = price(t, s, o)
            p = rates.pop("full")
            y = t["win"].astype(float)
            order = np.lexsort((np.arange(len(y)), t["tick"], t["r"]))
            first = order[np.r_[True, np.diff(t["r"][order]) != 0]]
            for scope, ix in dict(all=np.arange(len(y)), first=first).items():
                stat = bootstrap(d, t["r"][ix])
                a = (p[ix] - y[ix]) ** 2
                for ref, v in rates.items():
                    b = (v[ix] - y[ix]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope=scope,
                            ref=ref,
                            n=len(a),
                            mean=p[ix].mean(),
                            actual=y[ix].mean(),
                            score=a.mean(),
                            base=b.mean(),
                            **stat(b - a),
                        )
                    )
            print(s, age, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "andalusiteprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and ref=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
