"""Gun history and angular target switching in competing gun kills. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengeallpair16 import OUT, compare, fit, rotate, run, wrapper
from worldavengefire16 import records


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
    current = args[14]
    prior = args[16]["motion"][0]
    peer = rotate(10 * u + v)
    assert (v[peer] == v).all() and (u[peer] == u).all()
    if "hist" not in cache:
        key, inv = np.unique(u * 10 + s, return_inverse=True)
        # Column zero is a future label. Only keep history and present weapon state.
        cache["hist"] = [
            records(args[19] + dt, x, key // 10, key % 10)[:, 1:][inv] for dt, x in [(0, current), (16, now)]
        ]
    old, hist = cache["hist"]
    gap = now[u, v, :3] - now[u, s, :3]
    gap[:, 2] -= 19
    dist = np.linalg.norm(gap, axis=1).clip(1)

    def angle(x):
        yaw, pitch = np.deg2rad(x[u, s, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        return np.arccos(((gap * view).sum(1) / dist).clip(-1, 1))

    theta = angle(now)
    np.testing.assert_allclose(np.exp(-np.rad2deg(theta) / 15), mat[:, 7], atol=1e-6)
    width = 2 * np.arctan(16 / dist)
    line = mat[:, 9]
    diff = np.log2(1 + theta / width)
    focus = line * diff

    def change(x, y):
        return (np.log2(1 + angle(x) / width) - np.log2(1 + angle(y) / width)) * line

    turn = change(current, now)
    early = change(prior, current)
    extra = np.c_[line * theta, line * dist / 1000]
    aim = np.c_[extra, focus]
    switched = np.c_[aim, turn]
    allx = np.c_[hist, switched]
    repeat, trade = mat[:, 2:4].T
    bank = {
        "baseline": None,
        "ammo": hist[:, 5:],
        "fire": hist[:, :5],
        "gun": hist,
        "raw": extra,
        "width": aim,
        "turn": switched,
        "joint": allx,
        "stale": np.c_[old, aim, early],
        "swap": allx[peer],
        "historySwap": np.c_[hist[peer], switched],
        "burst": np.c_[allx, hist[:, 2] * focus, hist[:, 2] * turn],
    }
    tests = (
        [("joint", j) for j in ["baseline", "gun", "turn", "swap", "stale", "historySwap"]]
        + [(j, "baseline") for j in ["fire", "ammo", "gun", "turn"]]
        + [("width", "raw"), ("turn", "width"), ("burst", "joint")]
    )
    winners = {"direct": direct}
    for period, event in [("full", target), ("early", target & (lead[u] <= 0.5))]:
        scores = {}
        for name, f in bank.items():
            if period == "full" and f is None:
                prob = p
            else:
                x = np.c_[mat, potential, potential[rev]]
                if f is not None:
                    x = np.c_[x, f]
                co = np.vstack([fit(x, event, h, w[j : j + 5, idx], True, pen=30) for j in range(0, len(w), 5)])
                rate = np.exp((x * co[fold[u]]).sum(1))
                prob = rate / (1 + total(rate)[u])
            err = prob - event
            scores[name] = np.c_[total(err**2) + total(err) ** 2, total(err * repeat) ** 2, total(err * trade) ** 2]
            if period == "full":
                winners[name] = roles(prob)
            peak = np.zeros(len(g))
            np.maximum.at(peak, u, prob * repeat)
            pick = np.full(len(g), len(u))
            sel = (prob == peak[u]) & (repeat > 0)
            np.minimum.at(pick, u[sel], np.flatnonzero(sel))
            for cutoff in [0.1, 0.2, 0.4]:
                take = use & (peak >= cutoff)
                ok = take & np.r_[event, False][pick]
                audit.append(
                    dict(
                        split=split,
                        period=period,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        repeats=total(event * repeat)[use].sum(),
                        forecast=total(prob * repeat)[use].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        expected=peak[take].sum(),
                        half=(ok & (lead >= 0.5)).sum(),
                        second=(ok & (lead >= 1)).sum(),
                    )
                )
        compare(rows, meta, g, use, 16, "redirect_" + period, split, scores, tests, ["pair", "repeat", "trade"])
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "redirect_price",
        split,
        winners,
        tests + [("joint", "direct"), ("burst", "direct")],
        ["winner"],
    )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=[], extension=partial(study, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeredirect16_{key}.csv", index=False, float_format="%.10f")
