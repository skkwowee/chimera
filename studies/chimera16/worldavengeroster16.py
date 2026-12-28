"""Test nonlinear roster effects and audit subgroup calibration. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengeapproach16 import OUT, compare, core, experiment, fit, run


def study(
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
    cal,
    live,
    clock,
):
    count = live.reshape(-1, 2, 5).sum(2)
    n = pool(np.ones(len(k)))
    np.testing.assert_array_equal(n[k], base[:, 1])
    np.testing.assert_array_equal(n[k], count[k, a // 5])
    opp = count.sum(1) - n
    assert (opp[idx] >= 1).all() and n.max() == 4 and np.isfinite(clock[idx]).all()
    avg = np.column_stack([pool(x)[k] / n[k] for x in offset.T])
    both = np.c_[base, avg, offset - avg]
    c = n[k].astype(int)
    # Two contrasts orthogonal to intercept and count over 1..4.
    curve = np.array([[1, -1], [-1, 3], [-1, -3], [1, 1]])[c - 1]
    context = np.c_[opp[k], clock[k] / 115, a < 5]
    print(split, "rosters", np.unique(count[use], axis=0, return_counts=True), flush=True)
    access = base[:, 7:11] * (c == 4)[:, None]
    designs = {
        "base": base,
        "both": both,
        "curve": np.c_[both, curve],
        "log": np.c_[both, np.log(c)],
        "context": np.c_[both, context],
        "roster": np.c_[both, context, curve],
        "access": np.c_[both, context, access],
        "margin": np.c_[both, context, c < opp[k], c == opp[k]],
        "interaction": np.c_[both, context, curve, access],
        "static": np.c_[base, context, curve],
    }
    tests = [
        ("both", "base"),
        ("curve", "both"),
        ("log", "both"),
        ("context", "both"),
        ("roster", "context"),
        ("roster", "both"),
        ("roster", "static"),
        ("access", "context"),
        ("margin", "context"),
        ("interaction", "roster"),
        ("curve", "log"),
    ]
    series = meta.series.to_numpy()[g]

    def audit(mask, res):
        ids, rev = np.unique(series[mask], return_inverse=True)
        weights = np.random.default_rng(1624).multinomial(len(ids), np.ones(len(ids)) / len(ids), size=2000)
        gap = (weights @ np.bincount(rev, res[mask])) / (weights @ np.bincount(rev))
        return len(ids), *np.quantile(gap, [0.025, 0.975])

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
            mass = den / (1 + den)
            p = mass[k] * q
            np.testing.assert_allclose(pool(p), mass)
            err = (mass - actual) ** 2
            scores[name] = np.c_[err, pool((p - event) ** 2) + err, -np.log(np.where(actual, mass, 1 - mass))]
            if scope == "trade":
                winners[name] = loss(quiet + mass * (traded - quiet) + pool(p * risk) * (lost - traded))
            for size in [1, 2, 3, 4]:
                for band, m in [
                    ("all", use),
                    ("low", mass < 0.1),
                    ("mid", (mass >= 0.1) & (mass < 0.3)),
                    ("high", mass >= 0.3),
                ]:
                    mask = use & (n == size) & m
                    if not mask.any():
                        continue
                    ns, lo, hi = audit(mask, actual - mass)
                    cal.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=name,
                            size=size,
                            band=band,
                            reads=mask.sum(),
                            series=ns,
                            events=actual[mask].sum(),
                            expected=mass[mask].sum(),
                            gap=(actual - mass)[mask].mean(),
                            low=lo,
                            high=hi,
                        )
                    )
            peak = np.zeros(len(g))
            np.maximum.at(peak, k, p)
            chosen = np.full(len(g), len(p))
            np.minimum.at(chosen, k[p == peak[k]], np.flatnonzero(p == peak[k]))
            for threshold in [0.2, 0.4, 0.6]:
                sel = use & (peak >= threshold)
                ok = sel & np.r_[event, False][chosen]
                calls.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        threshold=threshold,
                        reads=use.sum(),
                        events=actual[use].sum(),
                        predicted=mass[use].sum(),
                        calls=sel.sum(),
                        correct=ok.sum(),
                        false=(sel & ~ok).sum(),
                        expected=peak[sel].sum(),
                        half=(ok & (dt >= 0.75)).sum(),
                        second=(ok & (dt >= 1.25)).sum(),
                    )
                )
        for label, mask in [("all", use), ("large", use & (n >= 3))]:
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                "roster_" + scope + "_" + label,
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
                "roster_price",
                split,
                winners,
                tests + [("roster", name) for name in ["state", "direct", "zero"]],
                ["winner"],
            )
        print(calls[-1], flush=True)


def wrapper(*args, cache, rows, calls, cal):
    clock = core()["clock"] + (args[20] + 16) / 64
    cb = partial(study, live=args[13], clock=clock, calls=calls, cal=cal)
    experiment(*args, cache=cache, rows=rows, calls=[], extension=cb)


if __name__ == "__main__":
    rows, calls, cal = [], [], []
    run(partial(wrapper, cache={}, rows=rows, calls=calls, cal=cal), motion=True)
    for key, items in [("scores", rows), ("calls", calls), ("cal", cal)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeroster16_{key}.csv", index=False, float_format="%.10f")
