"""Exact reassignment of movement among live responders. Development only."""

from functools import partial
from itertools import permutations

import numpy as np
import pandas as pd
from worldavengeapproach16 import OUT, compare, experiment, fit, run


def assignments(k, n):
    # Repeat each shorter list uniformly to cover all clocks in a single batch.
    assert n.max() <= 4
    all_orders = np.tile(np.arange(len(k)), (24, 1))
    wrong = np.tile(np.arange(len(k)), (18, 1))
    rng = np.random.default_rng(7721)
    shuffles = np.tile(np.arange(len(k)), (6, 1))
    for size in (3, 4):
        j = np.flatnonzero(n[k] == size).reshape(-1, size)
        assert (k[j] == k[j[:, :1]]).all()
        orders = np.array(list(permutations(range(size))))
        none = orders[(orders != np.arange(size)).all(1)]
        assert len(none) == {3: 2, 4: 9}[size]
        for tab, choices in [(all_orders, orders), (wrong, none)]:
            for i, row in enumerate(tab):
                row[j] = j[:, choices[i % len(choices)]]
        for row in shuffles:
            row[j] = np.take_along_axis(j, orders[rng.integers(len(orders), size=len(j))], axis=1)
    for tab in (all_orders, wrong, shuffles):
        assert (k[tab] == k).all() and (np.sort(tab, axis=1) == np.arange(len(k))).all()
    assert (wrong[:, n[k] >= 3] != np.flatnonzero(n[k] >= 3)).all()
    return all_orders, wrong, shuffles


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
):
    n = pool(np.ones(len(k)))
    active = use & (n >= 3)
    orders, wrong, shuffles = assignments(k, n)

    def mean(z):
        return np.column_stack([pool(x)[k] / n[k] for x in z.T])

    avg = mean(offset)
    dev = offset - avg
    shared = np.c_[base, avg]
    spread = mean(dev**2)
    np.testing.assert_allclose(spread, mean(dev[wrong[0]] ** 2), atol=1e-10)
    for scope, event, dt in [("trade", truth, lead), ("damage", a == hit[k], delay)]:
        actual = pool(event)

        def logits(x, event=event):
            co = fit(x, event, h, w[:, idx], True, pen=30)
            return x * co[fold[k]]

        raw = logits(base).sum(1)
        rate = np.exp(raw)
        frozen = rate / pool(rate)[k]

        def score(z, name=None, *, event=event, dt=dt, actual=actual, scope=scope, frozen=frozen):
            rate = np.exp(z)
            den = pool(rate)
            mass = den / (1 + den)
            p = mass[k] * frozen
            err = (mass - actual) ** 2
            q = rate / den[k]
            scores = np.c_[
                err, pool((p - event) ** 2) + err, -np.log(np.where(actual, mass, 1 - mass)), pool((q - event) ** 2)
            ]
            if scope == "trade":
                scores = np.c_[scores, loss(quiet + mass * (traded - quiet) + pool(p * risk) * (lost - traded))]
            if name:
                peak = np.zeros(len(g))
                np.maximum.at(peak, k, p)
                chosen = np.full(len(g), len(p))
                np.minimum.at(chosen, k[p == peak[k]], np.flatnonzero(p == peak[k]))
                for size in (3, 4, 0):
                    mask = active if size == 0 else active & (n == size)
                    for threshold in [0.2, 0.4, 0.6]:
                        sel = mask & (peak >= threshold)
                        ok = sel & np.r_[event, False][chosen]
                        calls.append(
                            dict(
                                split=split,
                                scope=scope,
                                model=name,
                                candidates=size,
                                threshold=threshold,
                                reads=mask.sum(),
                                events=actual[mask].sum(),
                                predicted=mass[mask].sum(),
                                calls=sel.sum(),
                                correct=ok.sum(),
                                false=(sel & ~ok).sum(),
                                expected=peak[sel].sum(),
                                half=(ok & (dt >= 0.75)).sum(),
                                second=(ok & (dt >= 1.25)).sum(),
                            )
                        )
            return scores

        parts = logits(np.c_[shared, dev])
        fixed = parts[:, :-2].sum(1)
        change = parts[:, -2:].sum(1)
        np.testing.assert_allclose(pool(change), 0, atol=1e-9)
        scores = {
            "base": score(raw, "base"),
            "mean": score(logits(shared).sum(1), "mean"),
            "spread": score(logits(np.c_[shared, spread]).sum(1), "spread"),
            "both": score(fixed + change, "both"),
        }
        for name, tab in [("random", orders), ("wrong", wrong)]:
            scores[name] = np.mean([score(fixed + change[j]) for j in tab], axis=0)
        scores["refit"] = np.mean([score(logits(np.c_[shared, dev[j]]).sum(1)) for j in shuffles], axis=0)
        tests = [("both", name) for name in scores if name != "both"] + [("spread", "mean"), ("random", "mean")]
        for label, mask in [
            ("all", use),
            ("eligible", active),
            ("three", active & (n == 3)),
            ("four", active & (n == 4)),
        ]:
            cols = [0, 1, 2] + ([4] if scope == "trade" else [])
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                "perm_" + scope + "_" + label,
                split,
                {j: x[:, cols] for j, x in scores.items()},
                tests,
                ["event", "player", "eventLog"] + (["winner"] if scope == "trade" else []),
            )
        compare(
            rows,
            meta,
            g,
            active & (actual > 0),
            16,
            "perm_" + scope + "_given",
            split,
            {j: x[:, 3:4] for j, x in scores.items()},
            tests,
            ["identity"],
        )
        print(calls[-1], flush=True)


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(experiment, cache={}, rows=rows, calls=[], extension=partial(study, calls=calls)), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeperm16_{key}.csv", index=False, float_format="%.10f")
