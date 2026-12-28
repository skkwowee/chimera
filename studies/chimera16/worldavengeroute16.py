"""Secondary opponents' routes to a trade. Development only."""

import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengebasis16 import state_design
from worldavengeguard16 import OUT, compare, core, fit, run, wrapper
from worldbroad16 import development
from worldlocalgate16 import lengths


def routes(idx, now, current):
    frame = development()[0].iloc[core()["r"][idx]]
    ref = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    for name in frame["map"].unique():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref[name]["sha256"]
    d, r, valid = lengths(pd.concat([frame, frame], ignore_index=True), np.concatenate([current[idx], now[idx]]))
    assert (r >= d).all()
    return [z.reshape(2, len(idx), 10, 10) for z in [d, r, valid]]


def study(
    rows,
    split,
    meta,
    g,
    use,
    k,
    truth,
    who,
    lead,
    down,
    lag,
    tick,
    designs,
    w,
    fold,
    pool,
    p,
    event,
    *,
    args,
    cache,
    calls,
    extension=None,
):
    now, u, s, v, *_ = cache["inputs"]
    actor = args[11]
    a = s[v == actor[u]]
    np.testing.assert_array_equal(k, u[v == actor[u]])
    idx, h = np.unique(k, return_inverse=True)
    if "route" not in cache:
        cache["route"] = routes(idx, now, args[14])
    direct, nav, valid = cache["route"]
    players = np.arange(10)
    live = now[k, :, 5] > 0
    ally = players // 5 == a[:, None] // 5
    enemy = live & ~ally & (players != actor[k, None])
    helpers = live & ally & (players != a[:, None])
    j = np.arange(len(k))

    def geometry(d):
        pair = np.exp(-d[h].astype(float) / 650)
        near = pair[j, :, a] * enemy
        group = pair[j, :, actor[k]] * enemy
        support = (pair * helpers[:, :, None]).max(1)

        def summary(x):
            return np.c_[x.max(1), x.sum(1)]

        return np.c_[summary(group), summary(near), summary(near * (1 - support))]

    straight = geometry(direct[1])
    np.testing.assert_allclose(straight, designs["isolated"][:, -6:], atol=1e-6)
    route = geometry(nav[1])
    reverse = geometry(nav[1].transpose(0, 2, 1))
    movement = straight - geometry(direct[0])
    motion = route - geometry(nav[0])
    pair = valid.all(0)[h]
    ok = (~enemy | (pair[j, :, a] & pair[j, :, actor[k]] & (~helpers[:, :, None] | pair).all(1))).all(1)
    motion[~ok] = 0
    flag = (~ok).astype(float)
    raw = designs["base"]
    z = np.c_[raw, straight, flag]
    both = np.c_[z, route - straight]
    features = {
        "base": raw,
        "line": designs["isolated"],
        "flag": z,
        "route": np.c_[raw, route, flag],
        "reverse": np.c_[raw, reverse, flag],
        "both": both,
        "straightMove": np.c_[z, movement],
        "move": np.c_[both, movement],
        "navMove": np.c_[both, motion],
    }
    tests = [
        ("line", "base"),
        ("route", "flag"),
        ("route", "reverse"),
        ("both", "flag"),
        ("straightMove", "flag"),
        ("move", "both"),
        ("navMove", "both"),
        ("navMove", "move"),
    ]
    if extension is not None:
        extension(
            rows,
            split,
            meta,
            g,
            use,
            k,
            a,
            idx,
            h,
            now,
            actor,
            enemy,
            cache,
            args,
            features,
            tests,
            truth,
            lead,
            w,
            fold,
            pool,
            nav,
            valid,
            calls,
        )
    obs = np.flatnonzero(truth)
    cond = {}
    joint = {}
    danger = {}
    for name, x in features.items():
        co = fit(x[obs], down[k[obs]], np.arange(len(obs)), w[:, k[obs]], True, pen=30)
        risk = expit((x * co[fold[k]]).sum(1))
        expected = pool(truth * risk)
        cond[name] = ((expected - down) ** 2)[:, None]
        d = pool(p * risk)
        danger[name] = d
        joint[name] = ((d - down) ** 2)[:, None]
        for cutoff in [0, 0.05, 0.1]:
            sel = use & (d >= cutoff)
            good = sel & down
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    trades=(event & use).sum(),
                    valid=(truth & ok & use[k]).sum(),
                    deaths=(down & use).sum(),
                    predicted=expected[event & use].sum(),
                    calls=sel.sum(),
                    correct=good.sum(),
                    false=(sel & ~good).sum(),
                    expected=d[sel].sum(),
                    half=(good & (lead + lag >= 0.75)).sum(),
                    second=(good & (lead + lag >= 1.25)).sum(),
                )
            )
    compare(rows, meta, g, use & event, 16, "route_observed", split, cond, tests, ["death"])
    compare(rows, meta, g, use, 16, "route_all", split, joint, tests, ["death"])
    side = np.where(actor < 5, 1.0, -1.0)
    ctx = np.c_[
        args[24],
        side,
        args[13].reshape(len(g), 2, 5).sum(2),
        now[:, :, 5].reshape(len(g), 2, 5).sum(2) / 100,
        now[np.arange(len(g)), actor, 5] / 100,
    ]
    state = state_design(ctx, side, use)[0]
    y = args[23]
    count = pool(np.ones(len(k))).clip(1)
    summary = np.column_stack([pool(col) / count for col in np.c_[straight, route - straight, flag].T])
    x = np.c_[state, side[:, None] * summary]
    pen = torch.full((x.shape[1] + 2,), 30.0, device="cuda", dtype=torch.float64)
    pen[state.shape[1] - 4 : state.shape[1]] = 10

    def coeff(mat):
        return fit(mat[idx], y[idx] * 0.998 + 0.001, np.arange(len(idx)), w[:, idx], True, pen=pen[: mat.shape[1]])[
            fold
        ]

    def loss(prob):
        assert ((prob >= 0) & (prob <= 1)).all()
        return ((prob - y) ** 2)[:, None]

    winners = {key: loss(expit((mat * coeff(mat)).sum(1))) for key, mat in [("direct", x), ("state", state)]}
    co = coeff(np.c_[x, side * event, side * down])
    logit = (x * co[:, :-2]).sum(1)
    quiet = expit(logit)
    traded = expit(logit + side * co[:, -2])
    lost = expit(logit + side * co[:, -2:].sum(1))
    winners["zero"] = loss(quiet)
    for name, d in danger.items():
        winners[name] = loss(quiet + pool(p) * (traded - quiet) + d * (lost - traded))
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "route_price",
        split,
        winners,
        tests + [("both", j) for j in ["state", "direct", "zero"]] + [("direct", "state")],
        ["winner"],
    )
    print(calls[-1], flush=True)


def callback(*args, cache, rows, calls, extension=None):
    wrapper(
        *args,
        cache=cache,
        rows=rows,
        calls=[],
        extension=partial(study, args=args, cache=cache, calls=calls, extension=extension),
    )


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(callback, cache={}, rows=rows, calls=calls), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeroute16_{key}.csv", index=False, float_format="%.10f")
