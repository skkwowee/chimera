"""Team movement and trade occurrence with frozen responder probabilities. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengeapproach16 import OUT, compare, experiment, fit, run


def team(
    rows,
    split,
    meta,
    g,
    use,
    k,
    sw,
    a,
    one,
    origin,
    before,
    after,
    base,
    offset,
    w,
    fold,
    idx,
    h,
    pool,
    truth,
    lead,
    hit,
    delay,
    risk,
    quiet,
    traded,
    lost,
    loss,
    prices,
    *,
    calls,
):
    n = pool(np.ones(len(k)))
    np.testing.assert_array_equal(n[k], base[:, 1])
    multi = n > 1

    def mean(z):
        return np.column_stack([pool(x)[k] / n[k] for x in z.T])

    def maximum(z):
        out = np.full((len(g), z.shape[1]), -np.inf)
        np.maximum.at(out, k, z)
        return out[k]

    avg = mean(offset)
    np.testing.assert_allclose(avg, mean(offset[sw]), atol=1e-10)
    # Approach appends distances to killer and victim, ammo, reload, then eight motion columns.
    assert base.shape[1] == 27
    near = base[:, [-11]]
    isnear = near == maximum(near)
    nearest = mean(offset * isnear) / mean(isnear)
    fastest = maximum(offset)
    speed = mean(base[:, [-8, -4]])
    np.testing.assert_allclose(speed, mean(np.c_[np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)] / 60))
    # Each candidate against every other surviving teammate at tick -1.
    alt = np.zeros_like(offset)
    j = np.arange(len(k))
    for step in range(1, int(n.max())):
        j = sw[j]
        active = n[k] > step
        assert (a[j[active]] != a[active]).all()
        gap = one[k, a[j], :2] - origin

        def norm(x):
            return np.linalg.norm(x, axis=1)

        move = np.c_[norm(gap + before) - norm(gap), norm(gap) - norm(gap - after)] / 60
        alt[active] += move[active] / (n[k[active], None] - 1)
    common = np.c_[base, speed]
    gated = avg * multi[k, None]
    designs = {
        "base": base,
        "individual": np.c_[base, offset],
        "mean": np.c_[base, avg],
        "maximum": np.c_[base, fastest],
        "nearest": np.c_[base, nearest],
        "pre": np.c_[base, avg[:, 0]],
        "post": np.c_[base, avg[:, 1]],
        "deviation": np.c_[base, offset - avg],
        "rotate": np.c_[base, offset[sw] - avg],
        "earlyDev": np.c_[base, (offset - avg)[:, 0]],
        "lateDev": np.c_[base, (offset - avg)[:, 1]],
        "peerDev": np.c_[base, alt - mean(alt)],
        "both": np.c_[base, avg, offset - avg],
        "speed": common,
        "site": np.c_[common, gated],
        "peers": np.c_[common, mean(alt)],
        "aligned": np.c_[common, gated, mean((offset - avg) ** 2) * multi[k, None]],
    }
    tests = (
        [("mean", j) for j in ["base", "individual", "nearest", "maximum", "pre", "post", "deviation"]]
        + [(j, "base") for j in ["nearest", "maximum", "pre", "post", "individual", "deviation", "speed"]]
        + [("both", "mean"), ("site", "speed"), ("site", "peers"), ("aligned", "site")]
        + [("deviation", j) for j in ["rotate", "earlyDev", "lateDev", "peerDev", "individual"]]
        + [("both", "base")]
    )
    for scope, event, dt in [("trade", truth, lead), ("damage", a == hit[k], delay)]:
        scores = {}
        winners = {}
        actual = pool(event)
        for name, x in designs.items():
            co = fit(x, event, h, w[:, idx], True, pen=30)
            rate = np.exp((x * co[fold[k]]).sum(1))
            den = pool(rate)
            if name == "base":
                q = rate / den[k]
                np.testing.assert_allclose(pool(q)[idx], 1)
            mass = den / (1 + den)
            p = mass[k] * q
            np.testing.assert_allclose(pool(p), mass)
            err = (mass - actual) ** 2
            scores[name] = np.c_[err, pool((p - event) ** 2) + err, -np.log(np.where(actual, mass, 1 - mass))]
            if scope == "trade":
                winners[name] = loss(quiet + mass * (traded - quiet) + pool(p * risk) * (lost - traded))
            peak = np.zeros(len(g))
            np.maximum.at(peak, k, p)
            chosen = np.full(len(g), len(p))
            np.minimum.at(chosen, k[p == peak[k]], np.flatnonzero(p == peak[k]))
            for cutoff in [0.2, 0.4, 0.6]:
                take = use & (peak >= cutoff)
                ok = take & np.r_[event, False][chosen]
                calls.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=actual[use].sum(),
                        predicted=mass[use].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        expected=peak[take].sum(),
                        half=(ok & (dt >= 0.75)).sum(),
                        second=(ok & (dt >= 1.25)).sum(),
                    )
                )
        for suffix, mask in [("all", use), ("multi", use & multi)]:
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                "team_" + scope + "_" + suffix,
                split,
                scores,
                tests,
                ["event", "player", "eventLog"],
            )
        if scope == "trade":
            np.testing.assert_allclose(winners["base"], prices["both"])
            winners.update({name: prices[name] for name in ["state", "direct", "zero"]})
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "team_price",
                split,
                winners,
                tests + [("mean", j) for j in ["state", "direct", "zero"]],
                ["winner"],
            )
        print(calls[-1], flush=True)


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(experiment, cache={}, rows=rows, calls=[], extension=partial(team, calls=calls)), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeteam16_{key}.csv", index=False, float_format="%.10f")
