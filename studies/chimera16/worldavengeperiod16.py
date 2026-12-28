"""Fixed-horizon competing gun kills in two periods. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengerace16 import OUT, compare, experiment, fit, labels, run


def windows(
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
    w,
    fold,
    tick,
    calls,
    cal,
):
    first = np.full(len(g), np.inf)
    truth, lead, _ = labels(tick, u, s, v, first=first)
    np.testing.assert_array_equal(truth, target)
    idx, h = np.unique(u, return_inverse=True)
    assert (first[idx] > 16).all() and (np.diff(h) >= 0).all()
    early = target & (first[u] <= 48)
    late = target & ~early
    tied = (first <= 48) & (total(early) == 0)
    eligible = first > 48
    # A round ending without a qualifying kill stays a negative for the fixed horizon.
    a = w[:, idx]
    weights = np.c_[a, a * eligible[idx]]
    survival = (a @ eligible[idx]) / (a @ (eligible[idx] | tied[idx]))
    group = np.r_[h, h + len(idx)]
    y = np.r_[early, late]

    def predict(cols):
        x = np.c_[mat, np.ones(len(mat)), mat[:, cols]]
        x0 = x.copy()
        x0[:, mat.shape[1] :] = 0
        design = np.vstack([x0, x])
        reg = torch.full((design.shape[1],), 30.0, device="cuda", dtype=torch.float64)
        reg[mat.shape[1]] = 0
        co = np.vstack([fit(design, y, group, weights[j : j + 4], True, pen=reg) for j in range(0, len(a), 4)])

        def prob(z):
            rate = np.exp((z * co[fold[u]]).sum(1))
            return rate / (1 + total(rate)[u])

        p = prob(x0)
        q = prob(x)
        marginal = q * (1 - total(p)[u]) * survival[fold[u]]
        assert (total(p + marginal) <= 1 + 1e-9).all()
        return p, marginal, q

    role = mat[:, 2:4]
    roles = np.c_[role, 1 - role.sum(1)]
    flags = sign[:, None] * roles
    obs = np.column_stack([total(target * r) for r in flags.T])
    coef = value(np.c_[state, obs], pen=torch.cat([pen, pen.new_full((3,), 30)]))
    base = (state * coef[:, :-3]).sum(1)
    delta = expit(base[u] + (coef[u, -3:] * flags).sum(1)) - expit(base[u])
    scores = {}
    timing = {}

    def evaluate(name, p):
        err = p - target
        scores[name] = np.c_[
            total(err**2) + total(err) ** 2, total(err * role[:, 0]) ** 2, total(err * role[:, 1]) ** 2
        ]
        winners[name + "Mix"] = loss(expit(base) + total(p * delta))
        peak = np.zeros(len(g))
        np.maximum.at(peak, u, p)
        chosen = np.full(len(g), len(p))
        np.minimum.at(chosen, u[p == peak[u]], np.flatnonzero(p == peak[u]))
        for cutoff in [0.2, 0.4, 0.6]:
            sel = use & (peak >= cutoff)
            ok = sel & np.r_[target, False][chosen]
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    early=(use & (total(early) > 0)).sum(),
                    late=(use & (total(late) > 0)).sum(),
                    early_ties=(use & tied).sum(),
                    late_ties=(use & eligible & np.isfinite(first) & (total(target) == 0)).sum(),
                    calls=sel.sum(),
                    correct=ok.sum(),
                    false=(sel & ~ok).sum(),
                    expected=peak[sel].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )

    evaluate("single", fresh)
    np.testing.assert_allclose(winners["singleMix"], winners["freshRole"])
    for name, cols in [("clock", []), ("role", [2, 3, -4, -3, -2, -1]), ("all", list(range(1, mat.shape[1])))]:
        p, r, q = predict(cols)
        evaluate(name, p + r)
        timing[name] = np.c_[
            total((p - early) ** 2 + (r - late) ** 2) + total(p + r - target) ** 2,
            total(p - early) ** 2,
            total(r - late) ** 2,
        ]
        for window, risk, event, mask in [("early", p, early, use), ("lateConditional", q, late, use & eligible)]:
            for label, k in zip(["repeat", "trade", "other"], roles.T, strict=True):
                pred = total(k * risk)
                actual = total(k * event)
                ix = np.flatnonzero(mask)
                for j, b in enumerate(np.array_split(ix[np.argsort(pred[ix])], 3)):
                    cal.append(
                        dict(
                            split=split,
                            model=name,
                            window=window,
                            role=label,
                            third=j + 1,
                            n=len(b),
                            expected=pred[b].sum(),
                            observed=actual[b].sum(),
                        )
                    )
    tests = [(key, "single") for key in timing] + [("role", "clock"), ("all", "clock"), ("all", "role")]
    compare(rows, meta, g, use, 16, "horizon", split, scores, tests, ["pair", "repeat", "trade"])
    compare(rows, meta, g, use, 16, "window", split, timing, tests[3:], ["pairTime", "early", "late"])
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "price",
        split,
        winners,
        [(key + "Mix", other + "Mix") for key, other in tests] + [(key + "Mix", "direct") for key in timing],
        ["winner"],
    )
    print(calls[-1], flush=True)


def study(*args, cache, rows, calls, cal):
    cb = partial(windows, w=args[4], fold=args[5], tick=args[19], calls=calls, cal=cal)
    experiment(*args, cache=cache, rows=rows, audit=[], extension=cb)


if __name__ == "__main__":
    rows, calls, cal = [], [], []
    run(partial(study, cache={}, rows=rows, calls=calls, cal=cal), motion=True)
    for key, items in [("scores", rows), ("calls", calls), ("cal", cal)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeperiod16_{key}.csv", index=False, float_format="%.10f")
