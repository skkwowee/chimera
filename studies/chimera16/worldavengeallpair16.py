"""Forecast every live opposing gun-kill pair with firing angles and price alternative victims. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengepeek16 import angles
from worldavengerace16 import OUT, compare, experiment, fit, labels, rotate, run


def study(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    sign,
    now,
    target,
    fresh,
    mat,
    total,
    state,
    pen,
    value,
    loss,
    winners,
    *,
    args,
    cache,
    calls,
    extension=None,
):
    w, fold = args[4:6]
    truth, lead, rev = labels(args[19], u, s, v)
    np.testing.assert_array_equal(truth, target)
    if "angles" not in cache:
        cache["angles"] = angles(now, args[20], u, s, v, cache["inputs"][-1])
    ray = cache["angles"][u, s, v]
    np.testing.assert_array_equal(ray[:, 1] == 1, mat[:, 9] > 0)
    potential = ray * (ray[:, 1, None] < 1)
    idx, h = np.unique(u, return_inverse=True)

    def predict(f):
        x = np.c_[mat, f, f[rev]]
        co = np.vstack([fit(x, target, h, w[j : j + 5, idx], True, pen=30) for j in range(0, len(w), 5)])
        rate = np.exp((x * co[fold[u]]).sum(1))
        return rate / (1 + total(rate)[u])

    key = 10 * u + s
    swap = rotate(key)
    p = predict(potential[:, 1])
    group = np.bincount(key)
    count = group[key]
    uniform = np.bincount(key, p)[key] / count
    np.testing.assert_allclose(np.bincount(key, p), np.bincount(key, p[swap]), atol=1e-10)
    repeat, trade = mat[:, 2:4].T
    other = 1 - repeat - trade
    scores = {}
    for name, prob in [
        ("old", fresh),
        ("peek", p),
        ("dry", predict(potential[:, 0])),
        ("wrong", predict(potential[swap, 1])),
        ("uniform", uniform),
    ]:
        err = prob - target
        null = total(err) ** 2
        victim = np.bincount(10 * u + v, err, minlength=10 * len(g)).reshape(-1, 10)
        scores[name] = np.c_[
            total(err**2) + null,
            (victim**2).sum(1) + null,
            total(err * repeat) ** 2,
            total(err * trade) ** 2,
            total(err * other) ** 2,
        ]
        peak = np.zeros(len(g))
        np.maximum.at(peak, u, prob)
        pick = np.full(len(g), len(u))
        np.minimum.at(pick, u[prob == peak[u]], np.flatnonzero(prob == peak[u]))
        for cutoff in [0.2, 0.4, 0.6]:
            take = use & (peak >= cutoff)
            ok = take & np.r_[target, False][pick]
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    events=total(target)[use].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    expected=peak[take].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "allpair",
        split,
        scores,
        [("peek", j) for j in scores if j != "peek"],
        ["pair", "victim", "repeat", "trade", "other"],
    )
    inv = now[u, v, 5:8] / np.array([100.0, 100.0, 4500.0])
    avg = np.column_stack([np.bincount(key, x)[key] / count for x in inv.T])
    rel = inv - avg
    mult = np.bincount(10 * u + v)[10 * u + v]
    stock = np.column_stack([total(sign * x / mult) for x in inv[:, 1:].T])
    flags = sign[:, None] * np.c_[np.ones(len(u)), count == 1, 1 / count, avg[:, 0], rel[:, 0]]

    def exposure(threat):
        return np.column_stack([total(threat * x) for x in flags.T])

    direct = {}
    for tag, extra in [
        ("inventory", stock),
        ("current", np.c_[stock, exposure(mat[:, 10])]),
        ("potential", np.c_[stock, exposure(mat[:, 10]), exposure(potential[:, 1])]),
    ]:
        x = np.c_[state, extra]
        reg = torch.cat([pen, pen.new_full((2,), 30), pen.new_full((extra.shape[1] - 2,), 10)])

        def price(f, x=x, reg=reg):
            obs = np.column_stack([total(target * col) for col in f.T])
            co = value(np.c_[x, obs], pen=torch.cat([reg, pen.new_full((f.shape[1],), 30)]))
            raw = (x * co[:, : x.shape[1]]).sum(1)
            null = expit(raw)
            shift = expit(raw[u] + (co[u, x.shape[1] :] * f).sum(1)) - null[u]
            return lambda prob: loss(null + total(prob * shift))

        role = sign[:, None] * np.c_[repeat, trade, other]
        simple = price(sign[:, None])
        np.testing.assert_allclose(simple(p), simple(p[swap]), atol=1e-10)
        hp = price(flags)
        gear = price(np.c_[flags, sign[:, None] * rel[:, 1:]])
        roles = price(role)
        specific = price(np.c_[role, flags[:, 1:]])
        keep = rotate(2 * key + trade.astype(int))
        np.testing.assert_array_equal(role, role[keep])
        direct[tag] = loss(expit((x * value(x, pen=reg)).sum(1)))
        if tag == "current" and extension is not None:
            cache["current_price"] = (x, reg, price, role, value, loss)
            extension(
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
                potential[:, 1],
                p,
                roles,
                direct[tag],
            )
            del cache["current_price"]
        models = {
            "direct": direct[tag],
            "trade": price((sign * trade)[:, None])(p),
            "side": simple(p),
            "role": roles(p),
            "old": roles(fresh),
            "team": price(flags[:, :4])(p),
            "hp": hp(p),
            "gear": gear(p),
            "swap": hp(p[swap]),
            "uniform": hp(uniform),
            "specific": specific(p),
            "preserved": specific(p[keep]),
            "zero": specific(np.zeros_like(p)),
        }
        tests = (
            [("specific", j) for j in ["direct", "trade", "role", "preserved", "zero"]]
            + [("hp", j) for j in ["direct", "team", "swap", "uniform"]]
            + [("gear", "hp"), ("role", "trade"), ("role", "side"), ("role", "old"), ("role", "direct")]
        )
        compare(rows, meta, g, use, 16, "allpair_" + tag, split, models, tests, ["winner"])
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "allpair_direct",
        split,
        direct,
        [("current", "inventory"), ("potential", "current")],
        ["winner"],
    )
    print(calls[-1], flush=True)


def wrapper(*args, cache, rows, calls, extension=None):
    experiment(
        *args,
        cache=cache,
        rows=rows,
        audit=[],
        extension=partial(study, args=args, cache=cache, calls=calls, extension=extension),
    )


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=calls), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeallpair16_{key}.csv", index=False, float_format="%.10f")
