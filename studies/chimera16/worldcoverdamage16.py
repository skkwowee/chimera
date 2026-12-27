"""At kill +16 ticks, predict the teammate damaging that opponent in the next second. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldcoverturn16 import main as run
from worldcoverunique16 import bearings_at_turn, evaluate


def damage(tick, r, a, b):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    times = np.full((len(tick), 10, 10), 999)
    prior = np.zeros_like(times)
    for k in np.unique(r):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, s, v, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k] - 16
        hit = (s >= 0) & (v >= 0) & (gun == 1) & (kind == 0) & (hp > 0)
        early = hit & (dt >= -32) & (dt <= 0)
        prior[k, s[early], v[early]] = 1
        late = hit & (dt > 0) & (dt <= 64)
        np.minimum.at(times[k], (s[late], v[late]), dt[late])
    return times[r, a, b], prior[r, a, b], prior[r, b, a]


def study(
    rows,
    audit,
    split,
    meta,
    g,
    mask,
    w,
    fold,
    r,
    a,
    b,
    base,
    own,
    threat,
    wrong,
    start,
    end,
    live,
    y,
    row,
    p,
    q,
    role,
    current,
    future,
    tick,
    checks,
    extension=None,
):
    margin, separation = bearings_at_turn(row, p, q, role, current, future, r, a, b, end)
    evaluate(checks[0], checks[1], split, meta, g, mask, w, fold, r, a, base, own, threat, wrong, y, margin, separation)
    dt, early, reverse = damage(tick, r, a, b)
    alive = future[:, :, 5] > 0
    valid = live & alive[r, b]
    hit = dt <= 64
    unique = y & (margin >= 5)
    close = unique & (end <= 10)
    for name, z in [
        ("all", valid),
        ("turn", y),
        ("unique", unique),
        ("close", close),
        ("far", unique & ~close),
        ("new", unique & (threat[:, 2] > 0)),
    ]:
        sel = mask[r] & z
        ok = sel & valid
        print(split, name, sel.sum(), ok.sum(), hit[ok].sum(), flush=True)
        audit.append(
            dict(
                split=split,
                group=name,
                pairs=sel.sum(),
                live=ok.sum(),
                hits=(hit & ok).sum(),
                no_recent_hit=(ok & hit & (early == 0)).sum(),
                quarter_lead=(ok & hit & (dt >= 16)).sum(),
            )
        )

    def total(v):
        return np.bincount(r, v, minlength=len(g))

    n = total(valid)
    train = np.flatnonzero(valid)
    weights = w[:, r[train]] / n[r[train]]
    assert not weights[fold[r[train]], np.arange(len(train))][mask[r[train]]].any()
    gap = future[r, b, :3] - future[r, a, :3]
    gap[:, 2] -= 19
    dist = np.linalg.norm(gap, axis=1).clip(1)

    def aim(angles):
        yaw, pitch = np.deg2rad(angles).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        deg = np.rad2deg(np.arccos(((view * gap).sum(1) / dist).clip(-1, 1)))
        return np.c_[deg / 100, np.exp(-deg / 15), np.exp(-deg / 3)]

    initial = current[r, a, 3:5]
    peer = rotate(alive)[r, a]
    delta = (future[r, peer, 3:5] - current[r, peer, 3:5] + 180) % 360 - 180
    stale = np.c_[base, own, threat, early, reverse, dist / 1000, aim(initial)]
    fresh = aim(future[r, a, 3:5])
    if extension is not None:
        return extension(
            rows,
            split,
            meta,
            g,
            mask,
            w,
            fold,
            row,
            p,
            q,
            tick,
            future,
            alive,
            r,
            a,
            b,
            train,
            valid,
            weights,
            n,
            total,
            hit,
            dt,
            stale,
            fresh,
            aim(initial + delta),
        )
    losses = {}

    def model(name, x):
        co = fit(x[train], hit[train], np.arange(len(train)), weights, True, pen=30)
        prob = expit((x * co[fold[r]]).sum(1))
        err = (prob - hit) ** 2
        losses[name] = (total(err * valid) / n.clip(1))[:, None]

    model("stale", stale)
    model("turn", np.c_[stale, unique, close])
    model("fresh", np.c_[stale, fresh])
    model("wrong", np.c_[stale, aim(initial + delta)])
    model("both", np.c_[stale, fresh, unique, close])
    tests = [("turn", "stale"), ("fresh", "stale"), ("fresh", "wrong"), ("both", "fresh")]
    compare(rows, meta, g, mask & (n > 0), 16, "damage", split, losses, tests, ["hit"])


if __name__ == "__main__":
    checks = ([], [])
    run(partial(study, checks=checks), "worldcoverdamage16")
    for key, data in zip(["scores", "audit"], checks, strict=True):
        ref = pd.read_csv(OUT / f"worldcoverunique16_{key}.csv")
        pd.testing.assert_frame_equal(pd.DataFrame(data), ref, atol=1e-7, check_dtype=False)
