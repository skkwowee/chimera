"""Weapon state in competing pair forecasts in competing gun kills. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengeallpair16 import OUT, compare, fit, rotate, run, wrapper


def study(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    now,
    target,
    lead,
    mat,
    total,
    args,
    cache,
    idx,
    h,
    rev,
    potential,
    p,
    roles,
    direct,
    *,
    audit,
):
    w, fold = args[4:6]

    keys, first, k, n = np.unique(10 * u + s, return_index=True, return_inverse=True, return_counts=True)
    t = keys // 10
    assert (np.diff(t) >= 0).all()
    ids, group = np.unique(t, return_inverse=True)
    np.testing.assert_array_equal(ids, idx)
    y = np.bincount(k, target)
    assert y.max() == 1

    def weapon(frame):
        # Zero can indicate a non-gun or missing sample. Clip counts, not magazine fractions.
        a, r, b = frame[u, s, 8:11].T
        return np.c_[a <= 0, a.clip(0, 30) / 30, r, b]

    own = weapon(now)
    old = weapon(args[14])
    peer = rotate(10 * u + v)
    np.testing.assert_array_equal(v[peer], v)
    np.testing.assert_array_equal(u[peer], u)
    np.testing.assert_array_equal(mat[peer, 1], mat[:, 1])
    np.testing.assert_array_equal(own[peer], own[peer][first][k])

    def predict(f):
        x = np.c_[mat, potential, potential[rev], f]
        co = np.vstack([fit(x, target, h, w[j : j + 5, idx], True, pen=30) for j in range(0, len(w), 5)])
        raw = np.exp((x * co[fold[u]]).sum(1))
        return raw / (1 + total(raw)[u])

    contact = mat[:, 10]
    cover = np.bincount(10 * u + v, contact)[10 * u + v] - contact

    def joint(f):
        return np.c_[f, f[rev]]

    def support(f):
        return np.c_[joint(f), f[:, 2] * cover, f[rev, 2] * cover[rev]]

    bank = dict(
        flat=p,
        ready=predict(own),
        wrong=predict(own[peer]),
        stale=predict(old),
        ammo=predict(own[:, :2]),
        reload=predict(own[:, 2]),
        scope=predict(own[:, 3]),
        both=predict(joint(own)),
        swapped=predict(joint(own[peer])),
        supported=predict(support(own)),
        coverSwap=predict(support(own[peer])),
    )
    tests = [(i, "flat") for i in bank if i != "flat"] + [
        ("ready", "wrong"),
        ("ready", "stale"),
        ("both", "ready"),
        ("both", "swapped"),
        ("supported", "both"),
        ("supported", "coverSwap"),
    ]
    scores = {}
    x, reg, price, role, value, loss = cache["current_price"]

    # Each live shooter contributes once plus their own aim-weighted exposure.
    def match(f):
        signed = mat[:, 1, None] * f
        z = np.column_stack([total(a * b) for a in signed.T for b in (1 / n[k], contact)])
        xx = np.c_[x, z]
        pen = torch.cat([reg, reg.new_full((z.shape[1],), 30)])
        return loss(expit((xx * value(xx, pen=pen)).sum(1))), price(role, x=xx, reg=pen)

    d, model = match(own)
    dw, wrongmodel = match(own[peer])
    winners = dict(
        direct=direct,
        matched=d,
        matchedWrong=dw,
        matchedFlat=model(p),
        matchedBoth=model(bank["both"]),
        matchedReady=model(bank["ready"]),
        matchedSwap=wrongmodel(bank["swapped"]),
    )
    tests_win = [
        ("matched", "direct"),
        ("matched", "matchedWrong"),
        ("matchedReady", "matched"),
        ("matchedBoth", "matched"),
        ("matchedBoth", "matchedFlat"),
        ("matchedBoth", "matchedSwap"),
        ("matchedBoth", "both"),
        ("ready", "direct"),
        ("both", "direct"),
    ]
    for name, prob in bank.items():
        assert (total(prob) < 1).all() and (prob > 0).all()
        err = prob - target
        sm = np.bincount(k, prob)
        null = total(err) ** 2
        scores[name] = np.c_[
            total(err**2) + null,
            np.bincount(t, (sm - y) ** 2, minlength=len(g)) + null,
            total(err * mat[:, 2]) ** 2,
            total(err * mat[:, 3]) ** 2,
        ]
        winners[name] = roles(prob)
        peak = np.zeros(len(g))
        np.maximum.at(peak, u, prob)
        pick = np.full(len(g), len(u))
        np.minimum.at(pick, u[prob == peak[u]], np.flatnonzero(prob == peak[u]))
        for cutoff in [0.2, 0.4, 0.6]:
            take = use & (peak >= cutoff)
            ok = take & np.r_[target, False][pick]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    expected=peak[take].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )
    compare(rows, meta, g, use, 16, "weapon", split, scores, tests, ["pair", "shooter", "repeat", "trade"])
    compare(rows, meta, g, use, 16, "weapon_price", split, winners, tests + tests_win, ["winner"])
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=[], extension=partial(study, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeweapon16_{key}.csv", index=False, float_format="%.10f")
