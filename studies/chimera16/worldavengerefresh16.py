"""Update responder survival only after the trade occurs. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from crocoitefeedraw16 import OFF, ROOT
from gapfresh16 import rotate
from scipy.special import expit
from worldavenge16 import OUT, compare, core, development, fit, labels, run
from worldavengesurvival16 import targets


def snapshots(tick, actor, who, lead):
    d = development()[0].iloc[core()["r"]].reset_index(drop=True)
    frames = np.zeros((len(d), 5, 10, 15), "f")
    assert list(OFF[:5]) == [-32, -16, -8, -1, 0]
    for (series, demo), ids in d.groupby(["series", "demo"]).indices.items():
        selected = ids[who[ids] >= 0]
        if not len(selected):
            continue
        with np.load(ROOT / f"{series}_{demo}.npz") as f:
            keys = {(t, p, v): i for i, (t, p, v) in enumerate(zip(f["t"], f["p"], f["w"], strict=True))}
            poses = f["x"][:, :5]
            for j in selected:
                i = keys.get((tick[j] + lead[j] * 64, who[j], actor[j]))
                if i is not None:
                    frames[j] = poses[i]
    return frames.transpose(1, 0, 2, 3)


def update(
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
):
    who, lead = labels(tick, np.unique(u), actor)
    down, delay = targets(tick, who, lead)
    lag32, lag16, lag8, before, now = snapshots(tick, actor, who, lead)
    after = live.copy()
    after[np.arange(len(x)), actor] = False
    ok = (who >= 0) & ((before[:, :, 5] > 0) == live).all(1) & ((now[:, :, 5] > 0) == after).all(1)
    j = np.flatnonzero(ok)
    h = who[j]
    assert after[j, h].all() and (delay[j[down[j]]] > 0).all()
    sel = use & ok
    for f in np.unique(fold[sel]):
        assert not np.isin(g[sel & (fold == f)], g[w[f] > 0]).any()
    alive = after[j]
    enemies = alive & (np.arange(10) // 5 != h[:, None] // 5)
    friends = alive & ~enemies
    peer = rotate(alive)

    def design(pos, angles, health, wrong=False):
        gap = pos[j, h, None, :3] - pos[j, :, :3]
        gap[:, :, 2] -= 19
        dist = np.linalg.norm(gap, axis=2).clip(1)
        yaw, pitch = np.deg2rad(angles[j, :, 3:5]).transpose(2, 0, 1)
        view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=2)
        if wrong:
            view = view[np.arange(len(j))[:, None], peer]
        aim = np.exp(-np.rad2deg(np.arccos(((view * gap).sum(2) / dist).clip(-1, 1))) / 15)
        near = np.exp(-dist / 650)
        return np.c_[
            np.ones(len(j)),
            enemies.sum(1),
            friends.sum(1),
            health[j, h, 5] / 100,
            lead[j],
            (enemies * near).sum(1),
            (enemies * aim).sum(1),
            (enemies * aim * near).sum(1),
        ]

    base = np.c_[np.ones(len(j)), enemies.sum(1), friends.sum(1), now[j, h, 5] / 100, lead[j]]
    side = np.where(h < 5, 1.0, -1.0)
    ctx = np.c_[base, side, (enemies * now[j, :, 5]).sum(1) / 100, (friends * now[j, :, 5]).sum(1) / 100]

    def predict(mat, target):
        co = fit(mat, target, np.arange(len(j)), w[:, j], True, pen=30)[fold[j]]
        return (co * mat).sum(1)

    def loss(p, target):
        a = np.zeros((len(x), 1))
        a[j, 0] = (p - target) ** 2
        return a

    target = y[j] * 0.998 + 0.001
    co = fit(np.c_[ctx, side * down[j]], target, np.arange(len(j)), w[:, j], True, pen=30)[fold[j]]
    quiet = expit((ctx * co[:, :-1]).sum(1))
    shift = expit((ctx * co[:, :-1]).sum(1) + side * co[:, -1]) - quiet
    values = {"direct": loss(expit(predict(ctx, target)), y[j])}
    scores = {}
    # Retrospective feature lags only. Trade identity, health and elapsed time stay current.
    history = {}
    for lag, state in [(8, lag8), (16, lag16), (32, lag32)]:
        assert ((state[j, :, 5] > 0) | ~alive).all()
        history[f"lag{lag}"] = design(state, state, now)
        history[f"aim{lag}"] = design(now, state, now)
        history[f"pos{lag}"] = design(state, now, now)
    for name, mat in [
        ("fresh", design(now, now, now)),
        ("base", base),
        ("old", design(x, x, x)),
        ("stale", design(x, x, now)),
        ("oldAim", design(now, x, now)),
        ("oldPos", design(x, now, now)),
        ("prior", design(before, before, now)),
        ("wrong", design(now, now, now, True)),
        *history.items(),
    ]:
        p = expit(predict(mat, down[j]))
        scores[name] = loss(p, down[j])
        values[name] = loss(quiet + p * shift, y[j])
        for cutoff in [0, 0.2, 0.4, 0.6]:
            call = sel[j] & (p >= cutoff)
            hit = call & down[j]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    trades=(use & (who >= 0)).sum(),
                    eligible=sel.sum(),
                    deaths=(sel & down).sum(),
                    rotatable=(sel[j] & (enemies.sum(1) > 1)).sum(),
                    calls=call.sum(),
                    correct=hit.sum(),
                    false=(call & ~hit).sum(),
                    expected=p[call].sum(),
                    half=(hit & (delay[j] >= 0.5)).sum(),
                    second=(hit & (delay[j] >= 1)).sum(),
                )
            )
    tests = [("fresh", key) for key in scores if key != "fresh"]
    compare(rows, meta, g, sel, 0, "after_trade", split, scores, tests, ["death"])
    compare(rows, meta, g, sel, 0, "updated", split, values, tests + [("fresh", "direct")], ["winner"])
    # Hold the scoring subset fixed so all three lagged frames follow the original kill.
    slow = sel & (lead > 0.5)
    pairs = [(f"lag{lag}", "stale") for lag in (8, 16, 32)]
    for subset, scope in [(sel, "time"), (slow, "slow")]:
        comparisons = pairs + [(a, b) for a, b in [("lag8", "lag16"), ("lag16", "lag32"), ("prior", "lag8")]]
        if scope == "slow":
            comparisons += [("fresh", key) for key in history]
        compare(rows, meta, g, subset, 0, scope, split, scores, comparisons, ["death"])
    print(audit[-1], flush=True)


if __name__ == "__main__":
    audit = []
    run(partial(update, audit=audit), "worldavengerefresh16", sequence=True, offset=0, at_kill=True)
    pd.DataFrame(audit).to_csv(OUT / "worldavengerefresh16_calls.csv", index=False, float_format="%.10f")
