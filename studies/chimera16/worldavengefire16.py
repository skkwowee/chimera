"""Separate recorded gunfire from damage to the same opponent over eight ticks. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldavengetransfer16 import OUT, compare, run, transfer
from worldbroad16 import core, development


def records(tick, mid, u, s):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    result = []
    for k, i in zip(u, s, strict=True):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, _, gun, kind, _ = log[lo:hi].T
        dt = stamp - tick[k]
        discharge = (a == i) & (gun == 1) & (kind == 2)
        past = np.unique(dt[discharge & (dt <= 0) & (dt > -32)])
        future = dt[discharge & (dt > 0) & (dt <= 8)]
        age = -past[-1] if len(past) else 32
        gap = past[-1] - past[-2] if len(past) > 1 else 32
        ammo, reload, scope = mid[k, i, 8:11]
        result.append(
            [
                bool(len(future)),
                age / 32,
                gap / 32,
                len(past) / 6,
                len(past) > 1 and 0 < gap - age <= 8,
                len(past) > 1 and gap <= age,
                ammo <= 0,
                np.clip(ammo, 0, 30) / 30,
                reload,
                scope,
            ]
        )
    return np.asarray(result, float)


def history(tick, mid, u, s, v):
    peer = rotate(mid[:, :, 5] > 0)[u, s]
    assert (mid[u, peer, 5] > 0).all()
    return np.c_[records(tick, mid, u, s), records(tick, mid, u, peer)[:, 1:]]


def evaluate(
    split,
    meta,
    g,
    use,
    u,
    base,
    timing,
    full,
    swap,
    follow,
    lethal,
    lead,
    weights,
    pool,
    predict,
    rows,
    extra,
    *,
    audit,
):
    m = len(u)
    fire = extra[:, 0]
    fired = fire[:m]
    assert (weights @ fire > 0).all() and (weights @ (1 - fire) > 0).all()
    no_fire = predict(None, follow, weights * (1 - fire), 0)
    scores = {}
    given = {}
    for name, x, pen in [
        ("prior", None, 0),
        ("old", full, 120),
        ("base", base, 120),
        ("peer", np.c_[full, extra[:, 10:]], 120),
        ("cadence", np.c_[base, extra[:, 1:6]], 120),
        ("ammo", np.c_[base, extra[:, 6:10]], 120),
        ("joint", np.c_[full, extra[:, 1:10]], 120),
        ("weak", np.c_[full, extra[:, 1:10]], 30),
        ("wrong", np.c_[swap, extra[:, 1:10]], 120),
    ]:
        pf = predict(x, fire, weights, pen)
        pc = predict(x, follow, weights * fire, pen)
        direct = predict(x, follow, weights, pen)
        hit = pf * pc + (1 - pf) * no_fire
        scores[name] = np.c_[pool((pf - fired) ** 2), pool((hit - follow[:m]) ** 2)]
        scores[name + "Direct"] = np.c_[scores[name][:, 0], pool((direct - follow[:m]) ** 2)]
        given[name] = (pool(fired * (pc - follow[:m]) ** 2) / pool(fired).clip(1e-8))[:, None]
        for cutoff in [0, 0.5, 0.7]:
            sel = use[u] & (hit >= cutoff)
            ok = sel & (follow[:m] > 0)
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    pairs=use[u].sum(),
                    fired=fired[use[u]].sum(),
                    pred_fire=pf[use[u]].sum(),
                    hits=follow[:m][use[u]].sum(),
                    without_fire=((1 - fired) * follow[:m])[use[u]].sum(),
                    calls=sel.sum(),
                    correct=ok.sum(),
                    false=(sel & ~ok).sum(),
                    expected=hit[sel].sum(),
                    four=(ok & (lead[:m] >= 4)).sum(),
                )
            )
    tests = [("joint", key) for key in given if key != "joint"] + [(key, "prior") for key in ["old", "ammo", "cadence"]]
    tests.extend([("ammo", "base"), ("cadence", "base")])
    compare(rows, meta, g, use, 8, "fire", split, scores, tests, ["discharge", "repeat"])
    compare(rows, meta, g, use & (pool(fired) > 0), 8, "given_fire", split, given, tests, ["conversion"])
    compare(
        rows,
        meta,
        g,
        use,
        8,
        "direct",
        split,
        {key: val[:, 1:] for key, val in scores.items()},
        [(key, key + "Direct") for key in given] + [("jointDirect", "oldDirect")],
        ["repeat"],
    )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows = []
    audit = []
    run(
        partial(transfer, cache={}, rows=rows, calls=[], enrich=history, extension=partial(evaluate, audit=audit)),
        motion=True,
    )
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengefire16_{key}.csv", index=False, float_format="%.10f")
