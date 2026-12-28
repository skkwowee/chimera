"""Forecast repeat gun damage at +8 without conditioning on survival at +16. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldcoversight16 import refresh
from worldrefresh16 import OFF, ROOT
from worldrefresh16 import main as run


def read(clocks, tick, actor, dead, current, after, row, p, q, offset=8):
    frame = int(np.flatnonzero(offset == OFF).item())
    assert offset in (8, 16, 24, 32)
    d = development()[0]
    r = core()["r"]
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    mid = np.zeros_like(current)
    for (series, demo), ix in d.iloc[r].groupby(["series", "demo"]).indices.items():
        sel = np.intersect1d(ix, clocks)
        if not len(sel):
            continue
        with np.load(ROOT / f"{series}_{demo}.npz") as f:
            lookup = {(t, a, b): i for i, (t, a, b) in enumerate(zip(f["t"], f["p"], f["w"], strict=True))}
            take = [lookup[tick[i], actor[i], dead[i]] for i in sel]
            x = f["x"][take, : frame + 1]
            np.testing.assert_array_equal(x[:, 4], current[sel])
            mid[sel] = x[:, frame]
    valid = ((mid[:, :, 5] > 0) == after).all(1) & ~mid[:, :, 13].any(1)
    u, s, v = row[valid[row]], p[valid[row]], q[valid[row]]
    data, _ = refresh(u, s, v, tick, mid, after, offset=offset)
    keep = data["hit"][:, 0] > 0
    u, s, v = u[keep], s[keep], v[keep]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    result = []
    for k, i, j in zip(u, s, v, strict=True):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k] - offset + 8
        pair = (a == i) & (b == j) & (gun == 1)
        hit = pair & (kind == 0) & (hp > 0)
        early = hit & (dt > 0) & (dt <= 8)
        assert early.any()
        late = (dt > 8) & (dt <= 16)
        follow = late & hit
        lethal = late & pair & (kind == 1)
        result.append(
            [
                early.sum(),
                (8 - dt[early].max()) / 8,
                follow.any(),
                lethal.any(),
                dt[follow].min() - 8 if follow.any() else 0,
            ]
        )
    return mid, u, s, v, data["hit"][keep], data["flash"][keep], np.asarray(result).T


def study(
    split,
    meta,
    g,
    mask,
    w,
    fold,
    clocks,
    h,
    row,
    p,
    q,
    actor,
    dead,
    after,
    current,
    role,
    designs,
    second,
    lookup,
    tick,
    *args,
    cache,
    rows,
    calls,
    offset=8,
    collect=None,
    enrich=None,
):
    if not cache:
        cache["data"] = read(clocks, tick, actor, dead, current, after, row, p, q, offset)
    mid, u, s, v, damage, flash, (count, age, follow, lethal, lead) = cache["data"]
    assert (lethal <= follow).all()
    n = np.bincount(u, minlength=len(g))
    use = mask & (n > 0)
    for j in np.unique(fold[use]):
        assert not np.isin(g[use & (fold == j)], g[w[j] > 0]).any()

    def pool(a):
        return np.bincount(u, a, minlength=len(g)) / n.clip(1)

    base = np.c_[np.ones(len(u)), mid[u, s, 5] / 100, mid[u, v, 5] / 100, damage[:, 0], damage[:, 2]]
    timing = np.c_[base, count, age]
    peer = rotate(after)

    def angle(x, i, j, who):
        gap = x[u, j, :3] - x[u, i, :3]
        gap[:, 2] -= 19
        dist = np.linalg.norm(gap, axis=1).clip(1)
        yaw, pitch = np.deg2rad(x[u, who, 3:5]).T
        vec = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        return np.exp(-dist / 650), np.exp(-np.rad2deg(np.arccos(((gap * vec).sum(1) / dist).clip(-1, 1))) / 15)

    near, aim = angle(mid, s, v, s)
    reverse = angle(mid, v, s, v)[1]
    swap = angle(mid, s, v, peer[u, s])[1]
    np.testing.assert_allclose(aim * flash[:, 0], flash[:, 1], atol=1e-6)

    def facing(a):
        return np.c_[timing, near, a, reverse, flash[:, 0], a * flash[:, 0], flash[:, 2:]]

    if collect is not None:
        if enrich is not None:
            return collect(
                u, base, timing, facing(aim), facing(swap), follow, lethal, lead, enrich(tick + offset, mid, u, s, v)
            )
        return collect(u, base, timing, facing(aim), facing(swap), follow, lethal, lead)

    def predict(x, label):
        co = fit(x, label * 0.998 + 0.001, np.arange(len(u)), w[:, u] / n[u], True, pen=30)[fold[u]]
        return expit((x * co).sum(1))

    scores = {}
    for name, x in [
        ("base", base),
        ("timing", timing),
        ("full", facing(aim)),
        ("swap", facing(swap)),
        ("access", np.c_[timing, near, flash[:, [0, 2]]]),
        ("weapon", np.c_[facing(aim), mid[u, s, 8].clip(0, 30) / 30, mid[u, s, 9:11]]),
    ]:
        prob = predict(x, follow)
        kill = predict(x, lethal)
        scores[name] = np.c_[pool((prob - follow) ** 2), pool((kill - lethal) ** 2)]
        for cutoff in [0, 0.5, 0.7]:
            sel = use[u] & (prob >= cutoff)
            ok = sel & (follow > 0)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    pairs=use[u].sum(),
                    hits=follow[use[u]].sum(),
                    lethal=lethal[use[u]].sum(),
                    pred_lethal=kill[use[u]].sum(),
                    calls=sel.sum(),
                    correct=ok.sum(),
                    false=(sel & ~ok).sum(),
                    expected=prob[sel].sum(),
                    four=(ok & (lead >= 4)).sum(),
                )
            )
    tests = [("full", k) for k in ["base", "timing", "swap", "access"]] + [("timing", "base"), ("weapon", "full")]
    compare(rows, meta, g, use, 8, "repeat", split, scores, tests, ["damage", "lethal"])
    print(calls[-1], flush=True)


if __name__ == "__main__":
    rows = []
    calls = []
    run(partial(study, cache={}, rows=rows, calls=calls), motion=True)
    for name, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengefollow16_{name}.csv", index=False, float_format="%.10f")
