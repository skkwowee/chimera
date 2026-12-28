"""Pre-kill and subsequent movement of prospective traders. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengeadvance16 import OUT, compare, fit, run, study
from worldavengebasis16 import state_design
from worldbroad16 import core, development


def damage(tick, idx, actor):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    who = np.full(len(ids), -1)
    lead = np.zeros(len(ids))
    for i in idx:
        lo, hi = np.searchsorted(log[:, 0], [ids[i], ids[i] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[i]
        valid = (
            (dt > 16)
            & (dt <= 80)
            & (a >= 0)
            & (a // 5 != actor[i] // 5)
            & (b == actor[i])
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
        )
        if valid.any():
            t = dt[valid].min()
            shooters = np.unique(a[valid & (dt == t)])
            if len(shooters) == 1:
                who[i] = shooters.item()
                lead[i] = t / 64
    return who, lead


def score(
    rows,
    split,
    meta,
    g,
    use,
    k,
    sw,
    truth,
    down,
    ctx,
    side,
    pool,
    full,
    risk,
    value,
    y,
    values,
    f,
    *,
    args,
    cache,
    calls,
    extension=None,
):
    w, fold = args[4:6]
    actor, dead, _, current, _, designs = args[11:17]
    prior, one = designs["motion"]
    now, u, s, v, who, lead, *_ = cache["inputs"]
    edge = v == actor[u]
    a = s[edge]
    np.testing.assert_array_equal(k, u[edge])
    idx, h = np.unique(k, return_inverse=True)
    assert (k == k[sw]).all() and (now[k, a, 5] > 0).all()
    if "damage" not in cache:
        cache["damage"] = damage(args[19], idx, actor)
    hit, delay = cache["damage"]
    np.testing.assert_array_equal(pool(a == hit[k])[idx], hit[idx] >= 0)
    origin = current[k, a, :2].astype(float)
    killer = current[k, actor[k], :2]
    victim = one[k, dead[k], :2]
    before = origin - prior[k, a, :2]
    after = now[k, a, :2] - origin

    def norm(x):
        return np.linalg.norm(x, axis=1)

    gap = killer - origin
    dist = norm(gap).clip(1)

    def motion(d, pre):
        residual = gap + d if pre else gap - d
        closing = (norm(residual) - norm(gap)) * (1 if pre else -1)
        lateral = np.abs(gap[:, 0] * d[:, 1] - gap[:, 1] * d[:, 0]) / dist
        return np.c_[norm(d) / 60, closing / 60, lateral / 60, (lateral / dist).clip(0, 1)]

    def support(d, pre):
        gap = victim - origin
        return (norm(gap + d) - norm(gap)) / 60 if pre else (norm(gap) - norm(gap - d)) / 60

    pre = motion(before, True)
    post = motion(after, False)

    def combined(j):
        return np.c_[
            motion(before[j], True), motion(after[j], False), support(before[j], True), support(after[j], False)
        ]

    moves = combined(np.arange(len(k)))
    base = np.c_[f, np.exp(-dist / 650), np.exp(-norm(victim - origin) / 650), now[k, a, 8] > 0, now[k, a, 9]]
    designs = {
        "fresh": f,
        "base": base,
        "before": np.c_[base, pre],
        "after": np.c_[base, post],
        "radial": np.c_[base, pre[:, :2], post[:, :2]],
        "both": np.c_[base, pre, post],
        "support": np.c_[base, moves],
        "swap": np.c_[base, combined(sw)],
    }
    tests = (
        [("support", j) for j in designs if j != "support"]
        + [("both", j) for j in ["base", "before", "after", "radial"]]
        + [("before", "base"), ("after", "base")]
    )
    state = state_design(ctx, side, use)[0]
    n = state.shape[1]
    x = np.c_[state, side[:, None] * np.column_stack([pool(col) for col in moves.T])]
    reg = torch.full((x.shape[1] + 2,), 30.0, device="cuda", dtype=torch.float64)
    reg[n - 4 : n] = 10

    def loss(p):
        assert ((p >= 0) & (p <= 1)).all()
        return ((p - y) ** 2)[:, None]

    prices = {
        "direct": loss(expit((x * value(x, pen=reg[:-2])).sum(1))),
        "state": loss(expit((state * value(state, pen=reg[:n])).sum(1))),
    }
    co = value(np.c_[x, side * pool(truth), side * down], pen=reg)
    raw = (x * co[:, :-2]).sum(1)
    quiet = expit(raw)
    traded = expit(raw + side * co[:, -2])
    lost = expit(raw + side * co[:, -2:].sum(1))
    prices["zero"] = loss(quiet)
    for scope, event, dt in [("trade", truth, lead), ("damage", a == hit[k], delay)]:
        scores = {}
        for name, z in designs.items():
            coeff = fit(z, event, h, w[:, idx], True, pen=30)
            rate = np.exp((z * coeff[fold[k]]).sum(1))
            p = rate / (1 + pool(rate)[k])
            mass = pool(p)
            err = (mass - pool(event)) ** 2
            scores[name] = np.c_[err, pool((p - event) ** 2) + err]
            if scope == "trade":
                if name == "fresh":
                    np.testing.assert_allclose(p, full)
                joint = pool(p * risk)
                prices[name] = loss(quiet + mass * (traded - quiet) + joint * (lost - traded))
                scores[name] = np.c_[scores[name], (joint - down) ** 2]
            peak = np.zeros(len(g))
            np.maximum.at(peak, k, p)
            chosen = np.full(len(g), len(k))
            np.minimum.at(chosen, k[p == peak[k]], np.flatnonzero(p == peak[k]))
            for cutoff in [0.2, 0.4, 0.6]:
                call = use & (peak >= cutoff)
                ok = call & np.r_[event, False][chosen]
                calls.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=pool(event)[use].sum(),
                        swappable=pool(event & (a != a[sw]))[use].sum(),
                        forecast=mass[use].sum(),
                        calls=call.sum(),
                        correct=ok.sum(),
                        false=(call & ~ok).sum(),
                        expected=peak[call].sum(),
                        half=(ok & (dt >= 0.75)).sum(),
                        second=(ok & (dt >= 1.25)).sum(),
                    )
                )
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "move_" + scope,
            split,
            scores,
            tests,
            ["event", "player"] + (["death"] if scope == "trade" else []),
        )
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "move_price",
        split,
        prices,
        tests + [("support", "direct"), ("support", "zero"), ("direct", "state")],
        ["winner"],
    )
    if extension is not None:
        extension(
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
            designs["both"],
            moves[:, -2:],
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
        )
    print(calls[-1], flush=True)


def experiment(*args, cache, rows, calls, extension=None):
    cb = partial(score, args=args, cache=cache, calls=calls, extension=extension)
    study(*args, cache=cache, rows=rows, calls=[], extension=cb)


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(experiment, cache={}, rows=rows, calls=calls), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeapproach16_{key}.csv", index=False, float_format="%.10f")
