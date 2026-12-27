"""Can the trader survive other opponents? Death within two seconds after the trade. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldavenge16 import OUT, compare, core, development, fit, run, study


def targets(tick, who, lead):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    down = np.zeros(len(tick), bool)
    delay = np.zeros(len(tick))
    for j in np.flatnonzero(who >= 0):
        lo, hi = np.searchsorted(log[:, 0], [ids[j], ids[j] + 1])
        _, stamp, _, victim, _, kind, _ = log[lo:hi].T
        dt = stamp - tick[j] - 64 * lead[j]
        death = (victim == who[j]) & (kind == 1) & (dt >= 0) & (dt <= 128)
        if death.any():
            down[j] = True
            delay[j] = dt[death].min() / 64
    return down, delay


def survival(
    rows,
    split,
    meta,
    g,
    use,
    tick,
    actor,
    who,
    lead,
    u,
    s,
    v,
    z,
    k,
    h,
    sw,
    truth,
    w,
    fold,
    pool,
    full,
    fields,
    winner,
    y,
    side,
    winners,
    counts,
):
    down, delay = targets(tick, who, lead)
    event = who >= 0
    # For each potential trader, exclude the opponent this branch removes.
    take = (s != actor[u]) & (v // 5 != actor[u] // 5)

    def incoming(a):
        return np.bincount(10 * u[take] + v[take], a[take], minlength=10 * len(use))[10 * k + h]

    count = incoming(np.ones(len(u)))
    detail = np.column_stack([incoming(col) for col in z[:, [6, 13, 15, 16, 14, 18]].T])
    size = pool(np.ones(len(k)))[k]
    shared = np.column_stack([pool(col)[k] / size for col in detail.T])
    hp = z[v == actor[u], 2]
    base = np.c_[np.ones(len(k)), count, size, hp]
    mat = np.c_[base, shared]
    obs = np.flatnonzero(truth)
    # Training-only rows have no assigned test fold. Check every scored round.
    for j in np.unique(fold[use]):
        held = use & (fold == j)
        assert not np.isin(g[held], g[w[j] > 0]).any()

    def predict(a):
        co = fit(a[obs], down[k[obs]], np.arange(len(obs)), w[:, k[obs]], True, pen=30)
        return expit((a * co[fold[k]]).sum(1))

    p = predict(np.c_[mat, detail])
    co = winner(np.c_[fields, side * event, side * down])
    raw = (fields * co[:, :-2]).sum(1)
    quiet = expit(raw)
    traded = expit(raw + side * co[:, -2])
    killed = expit(raw + side * co[:, -2:].sum(1))
    mass = pool(full)
    scores = {}
    given = {}
    values = {"direct": winners["direct"], "trade": winners["full"]}
    for name, risk in [
        ("specific", p),
        ("shared", predict(mat)),
        ("base", predict(base)),
        ("wrong", predict(np.c_[mat, detail[sw]])),
        ("rotate", p[sw]),
        ("uniform", pool(p)[k] / size),
    ]:
        lost = pool(full * risk)
        assert (lost <= mass + 1e-10).all()
        given[name] = pool(truth * (risk - down[k]) ** 2)[:, None]
        err = lost - down
        scores[name] = np.c_[err**2, err**2 + (mass - event - err) ** 2 + (mass - event) ** 2]
        pred = quiet + mass * (traded - quiet) + lost * (killed - traded)
        assert ((pred >= 0) & (pred <= 1)).all()
        values[name] = ((pred - y) ** 2)[:, None]
        for threshold in [0, 0.05, 0.1, 0.2]:
            call = use & (lost >= threshold)
            ok = call & down
            counts.append(
                dict(
                    split=split,
                    model=name,
                    threshold=threshold,
                    reads=use.sum(),
                    trades=(use & event).sum(),
                    deaths=(use & down).sum(),
                    swappable=(use[k] & truth & (size > 1)).sum(),
                    expected=lost[use].sum(),
                    given_expected=pool(truth * risk)[use].sum(),
                    calls=call.sum(),
                    correct=ok.sum(),
                    false=(call & ~ok).sum(),
                    expected_calls=lost[call].sum(),
                    half=(ok & (lead + delay >= 0.5)).sum(),
                    second=(ok & (lead + delay >= 1)).sum(),
                )
            )
    tests = [("specific", name) for name in scores if name != "specific"]
    compare(rows, meta, g, use & event, 0, "given_trade", split, given, tests, ["death"])
    compare(rows, meta, g, use, 0, "chain", split, scores, tests, ["death", "states"])
    compare(
        rows,
        meta,
        g,
        use,
        0,
        "chain_value",
        split,
        values,
        tests + [("specific", "trade"), ("specific", "direct")],
        ["winner"],
    )
    print(counts[-1], flush=True)


if __name__ == "__main__":
    counts = []
    run(
        partial(study, audit=[], extension=partial(survival, counts=counts)),
        "worldavengesurvival16",
        sequence=True,
        offset=0,
        at_kill=True,
    )
    pd.DataFrame(counts).to_csv(OUT / "worldavengesurvival16_calls.csv", index=False, float_format="%.10f")
