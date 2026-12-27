"""Forecast the next opposing gun kill on the observed killer within two seconds. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worlddamagepath16 import main as run
from worlddamagerescue16 import rotate
from worldreturntransfer16 import source_labels


def labels(tick, idx, actor):
    d = development()[0]
    t = core()
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    who = np.full(len(tick), -1)
    lead = np.zeros(len(tick))
    for k in idx:
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - tick[k]
        valid = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (kind == 1) & (gun == 1) & (dt > 0) & (dt <= 128)
        if valid.any():
            j = np.flatnonzero(valid & (dt == dt[valid].min()))
            if len(j) == 1 and b[j[0]] == actor[k]:
                who[k] = a[j[0]]
                lead[k] = dt[j[0]] / 64
    np.testing.assert_array_equal(who[idx] >= 0, source_labels(t, tick - t["tick"], idx, actor[idx]))
    return who, lead


def study(
    rows,
    split,
    meta,
    g,
    use,
    x,
    live,
    u,
    s,
    v,
    actor,
    data,
    index,
    first,
    death,
    sign,
    total,
    fields,
    winner,
    prob,
    conv,
    y,
    wins,
    tick,
    w,
    fold,
    z,
    audit,
    extension=None,
):
    edge = np.flatnonzero(v == actor[u])
    k = u[edge]
    h = s[edge]
    idx, group = np.unique(k, return_inverse=True)
    assert np.isin(np.flatnonzero(use), idx).all()
    who, lead = labels(tick, idx, actor)
    truth = who[k] == h
    sw = rotate(k)

    def pool(a):
        return np.bincount(k, a, minlength=len(use))

    event = who >= 0
    np.testing.assert_array_equal(pool(truth), event)

    def predict(mat):
        co = fit(mat, truth, group, w[:, idx], True, pen=30)
        odds = np.exp((mat * co[fold[k]]).sum(1))
        return odds / (1 + pool(odds)[k])

    f = z[edge]
    count = pool(np.ones(len(k)))
    base = np.c_[f[:, 0:4], count[k], f[:, 6:11]]
    aim = f[:, 11:15]
    access = f[:, 15:19]
    pooled = np.column_stack([pool(a)[k] for a in np.c_[aim, access, f[:, 6]].T])
    common = np.c_[base, pooled]
    full = predict(np.c_[common, aim, access])
    side = np.where(actor < 5, 1.0, -1.0)
    co = winner(np.c_[fields, side * event])
    raw = (fields * co[:, :-1]).sum(1)
    quiet = expit(raw)
    shift = expit(raw + side * co[:, -1]) - quiet
    winners = {"direct": wins["direct"], "off": ((quiet - y) ** 2)[:, None]}
    scores = {}
    for name, p in [
        ("full", full),
        ("pooled", predict(common)),
        ("noAim", predict(np.c_[common, access[:, [0, 2]]])),
        ("noAccess", predict(np.c_[common, aim])),
        ("uniform", pool(full)[k] / count[k]),
        ("swap", full[sw]),
    ]:
        mass = pool(p)
        assert (mass <= 1).all()
        err = (mass - event) ** 2
        scores[name] = np.c_[err, err + pool((p - truth) ** 2)]
        winners[name] = ((quiet + mass * shift - y) ** 2)[:, None]
        matrix = np.zeros((len(use), 10))
        matrix[k, h] = p
        for threshold in [0, 0.2, 0.4, 0.6]:
            call = use & (matrix.max(1) >= threshold)
            ok = call & (matrix.argmax(1) == who)
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=threshold,
                    reads=use.sum(),
                    returns=(use & event).sum(),
                    swappable=(use & event & (count > 1)).sum(),
                    mass=mass[use].sum(),
                    calls=call.sum(),
                    correct=ok.sum(),
                    false=(call & ~ok).sum(),
                    expected=matrix.max(1)[call].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )
    np.testing.assert_allclose(winners["full"], winners["swap"], atol=1e-10)
    tests = [("full", name) for name in scores if name != "full"]
    compare(rows, meta, g, use, 0, "retaliation", split, scores, tests, ["any", "player"])
    compare(
        rows, meta, g, use, 0, "value", split, winners, tests[:3] + [("full", "direct"), ("full", "off")], ["winner"]
    )
    if extension is not None:
        extension(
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
        )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    audit = []
    run(partial(study, audit=audit), "worldavenge16", sequence=True, offset=0, at_kill=True)
    pd.DataFrame(audit).to_csv(OUT / "worldavenge16_calls.csv", index=False, float_format="%.10f")
