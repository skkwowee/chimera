"""Clock and manpower in conditional trade value. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengefusion16 import OUT, callback, compare, fit, joint, run
from worldbroad16 import core


def study(
    rows,
    split,
    meta,
    g,
    use,
    k,
    a,
    idx,
    now,
    actor,
    args,
    ctx,
    side,
    state,
    y,
    w,
    fold,
    pool,
    truth,
    down,
    chosen,
    risks,
    sw,
    winners,
    *,
    audit,
):
    t = core()
    np.testing.assert_allclose(state[idx, 2], t["clock"][idx] / 115, atol=1e-6)
    elapsed = t["clock"] + (args[20] + 16) / 64
    remaining = 115 - elapsed
    late = np.clip(1 - remaining / 30, 0, 1)
    n0, n1, h0, h1, hp = ctx[:, -5:].T
    own = np.where(side > 0, n0, n1)
    opp = np.where(side > 0, n1, n0)
    np.testing.assert_array_equal(opp[idx], pool(np.ones(len(k)))[idx])
    margin = own - opp
    parity = margin == 1
    last = own == 1
    thin = opp == 1
    count = (own + opp).clip(1)
    urgency = elapsed / 115 - 0.5
    x = state.copy()
    x[:, 2] = elapsed / 115
    extra = np.c_[
        late, side * late, late * (n0 - n1), side * parity, np.log((n0 + 0.5) / (n1 + 0.5)), (n0 - n1) / count
    ]
    full = np.c_[x, extra]
    q = chosen["peek"]
    r = risks["peek"]
    np.testing.assert_allclose(pool(q), pool(q[sw]))
    obs = pool(truth)
    scores = {}
    predictions = {}

    def fit_value(z, reg):
        return fit(z[idx], y[idx] * 0.998 + 0.001, np.arange(len(idx)), w[:, idx], True, pen=reg)[fold]

    def save(key, p):
        assert ((p >= 0) & (p <= 1)).all()
        predictions[key] = p
        scores[key] = np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-12))]

    def penalty(z):
        reg = torch.full((z.shape[1],), 30.0, device="cuda", dtype=torch.float64)
        reg[state.shape[1] - 4 : state.shape[1]] = 10
        return reg

    for name, z in [("original", state), ("clock", x), ("direct", full)]:
        save(name, expit((z * fit_value(z, penalty(z))).sum(1)))
    np.testing.assert_allclose(scores["original"][:, :1], winners["stateDirect"])
    # First and second blocks change the logits for a trade, then trader death.
    common = side[:, None]
    team = np.c_[side, side * last, side * parity, side * (hp - 0.5)]
    fallen = np.c_[side, side * thin]
    timing = np.c_[side, side * urgency, side * late, np.ones(len(g))]
    mix = np.c_[team, timing[:, 1:]]
    reversal = np.c_[fallen, timing[:, 1:]]
    for key, z, trade, death, shrink in [
        ("replica", state, common, common, 30),
        ("fixed", full, common, common, 30),
        ("team", full, team, fallen, 30),
        ("time", full, timing, timing, 30),
        ("adaptive", full, mix, reversal, 30),
        ("strong", full, mix, reversal, 120),
    ]:
        design = np.c_[z, trade * obs[:, None], death * down[:, None]]
        reg = penalty(design)
        b = z.shape[1]
        d = b + trade.shape[1]
        reg[b + 1 : d] = shrink
        reg[d + 1 :] = shrink
        co = fit_value(design, reg)
        raw = (z * co[:, :b]).sum(1)
        traded = raw + (trade * co[:, b:d]).sum(1)
        lost = traded + (death * co[:, d:]).sum(1)
        quiet = expit(raw)
        gain = expit(traded) - quiet
        reversal_cost = expit(lost) - expit(traded)
        save(key + "Zero", quiet)
        for suffix, p, risk in [("", q, r), ("Swap", q[sw], r), ("Old", chosen["old"], risks["both"])]:
            save(key + suffix, quiet + pool(p) * gain + pool(p * risk) * reversal_cost)
        for tag, mask in [
            ("all", use),
            ("parity", use & parity),
            ("other", use & ~parity),
            ("last", use & last),
            ("late", use & (late > 0)),
            ("early", use & (late == 0)),
        ]:
            if not mask.any():
                continue
            audit.append(
                dict(
                    split=split,
                    model=key,
                    group=tag,
                    reads=mask.sum(),
                    rounds=len(np.unique(g[mask])),
                    trades=obs[mask].sum(),
                    deaths=down[mask].sum(),
                    actual=y[mask].sum(),
                    expected=predictions[key][mask].sum(),
                    direct=predictions["direct"][mask].sum(),
                    trade_shift=(-side * gain)[mask].mean(),
                    death_shift=(side * reversal_cost)[mask].mean(),
                )
            )
    np.testing.assert_allclose(scores["replica"][:, :1], winners["stateFull"])
    tests = [
        ("clock", "original"),
        ("direct", "clock"),
        ("direct", "original"),
        ("fixed", "direct"),
        ("team", "fixed"),
        ("time", "fixed"),
    ] + [
        (key, j)
        for key in ["adaptive", "strong"]
        for j in ["fixed", "original", "direct", key + "Zero", key + "Swap", key + "Old"]
    ]
    for label, mask in [("all", use), ("parity", use & parity), ("other", use & ~parity), ("late", use & (late > 0))]:
        compare(rows, meta, g, mask, 16, "swing_" + label, split, scores, tests, ["winner", "log"])
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    cb = partial(joint, audit=[], extension=partial(study, audit=audit))
    run(partial(callback, cache={}, rows=rows, calls=[], extension=cb), motion=True)
    for key, items in [("scores", rows), ("audit", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeswing16_{key}.csv", index=False, float_format="%.10f")
