"""Hemimorphite. Fixed development prices for 16 casualty states.

Separate out-of-series regression of survival at each clock. Rebuild
Scorodite prices for every age. The direct model gets current assets,
health, counts, bomb access and clock. Training adds realized personnel
margins to estimate prices for the 16 combinations. Held probabilities
integrate without using actual deaths. Never train a model with a held
forecast as a feature. Keep forecasts local. Test static helper risk,
all actions and actions conditioned on hypothetical losses in the duel.
"""

import time

import numpy as np
from hemimorphitebank16 import AGES, OUT, read
from history16 import development
from rhodonitecue16 import expit, forecast, groups, logistic, scaled

FILE = OUT / "hemimorphitebase-prices-local.npz"
Q = np.arange(4)
BITS = np.c_[Q % 2, Q // 2]


def pair(z, age, mask, cv):
    base = z["base" + str(age)]
    add = dict(full=z["add" + str(age)])
    v, s = (z["pair"][mask] <= 128).T
    _, p = forecast(base, add, dict(v=v), cv)
    g = p["v"]["full"]
    cond = []
    for i in (False, True):
        _, r = forecast(base, add, dict(k=s), (cv[0] & (v == i), cv[1]))
        cond.append(r["k"]["full"])
    a, b = cond
    return np.c_[(1 - g) * (1 - a), g * (1 - b), (1 - g) * a, g * b]


def terms(size):
    after = size[:, None, None, :] - BITS[None, :, None, :] - BITS[None, None, :, :]
    gap = after[..., 0] - after[..., 1]
    full = np.concatenate([2 * gap[..., None], (5 * gap / after.sum(-1).clip(1))[..., None], 3 * (after <= 0)], -1)
    mark = np.broadcast_to(np.eye(4)[None, :, None, :], (*gap.shape, 4))
    other = np.broadcast_to(BITS[None, None, :, :], (*gap.shape, 2))
    return np.concatenate([full, 3 * mark, 3 * other], -1)


def outside(z, h, k):
    n = h.sum()
    more = [z["static"][h]]
    if k != "static":
        more.append(z[k][h])
    more.extend(
        [
            np.broadcast_to((z["j"][h] < 5)[:, None, None], (n, 2, 1)),
            np.broadcast_to(np.arange(2)[None, :, None], (n, 2, 1)),
        ]
    )
    return np.concatenate(more, 2)


def fits(z, h, cv):
    size = z["size"][h]
    use = size > 1
    n = len(size)
    budget = z["budget"][h]
    lost = z["lost"][h]
    duel = z["pair"][h] <= 128
    case = duel @ np.array([1, 2])
    aux = lost @ np.array([1, 2])
    win = z["win"][h]
    extra = terms(size)
    residual = extra[np.arange(n), case, aux]
    asset = np.zeros(n)
    prices = np.zeros((n, 4, 4))
    models = {k: outside(z, h, k) for k in ["full", "static"]}
    out = {k: np.zeros((n, 2)) for k in models}
    joint = np.zeros((n, 4, 2))
    for a, b in zip(*cv, strict=True):
        base = scaled(budget, a)
        asset[b] = expit(base[b] @ logistic(base[a], win[a], penalty=100))
        coef = logistic(np.c_[base[a], residual[a]], win[a], penalty=100)
        m = base.shape[1]
        prices[b] = expit((base[b] @ coef[:m])[:, None, None] + extra[b] @ coef[m:])
        for k, v in models.items():
            tr = a[:, None] & use
            te = b[:, None] & use
            x = v[tr]
            u, sd = x.mean(0), x.std(0).clip(0.025)

            def norm(r, u=u, sd=sd):
                return np.c_[np.ones(len(r)), ((r - u) / sd).clip(-5, 5)]

            train = norm(x)
            test = norm(v[te])
            out[k][te] = expit(test @ logistic(train, lost[tr], penalty=100))
            if k == "full":
                i, j = np.where(tr)
                flag = np.c_[duel[i, j], duel[i, 1 - j], duel[i].all(1)]
                coef = logistic(np.c_[train, 3 * flag], lost[tr], penalty=100)
                i, j = np.where(te)
                states = np.stack([BITS[:, j], BITS[:, 1 - j], np.broadcast_to(BITS.all(1)[:, None], (4, len(j)))], -1)
                joint[i, :, j] = expit((test @ coef[:-3])[:, None] + (3 * states @ coef[-3:]).T)
    assert (prices > 0).all() and (asset > 0).all()
    np.testing.assert_array_equal(joint.sum(1) > 0, use)
    return dict(asset=asset, prices=prices, joint=joint, **out)


def main():
    d = development()[0]
    z = read()
    save = {k: z[k] for k in ("r", "tick", "idx", "age")}
    for age in AGES:
        h = z["age"] == age
        r = z["r"][h]
        for s, cv in groups(d, dict(r=r, frame=d.iloc[r])):
            start = time.monotonic()
            p = pair(z, age, h, cv)
            out = fits(z, h, cv)
            for k, v in dict(pair=p, **out).items():
                name = s + "_" + k
                if name not in save:
                    save[name] = np.empty((len(h), *v.shape[1:]))
                save[name][h] = v
            u, v = out["full"].T
            q = np.c_[(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]
            prob = (q[:, None, :] * p[:, :, None] * out["prices"]).sum((1, 2))
            score = ((prob - z["win"][h]) ** 2).mean()
            print(s, age, score, round(time.monotonic() - start, 2), flush=True)
            if s == "strict" and age == 16:
                np.testing.assert_allclose(score, 0.1481215093, atol=1e-8)
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
