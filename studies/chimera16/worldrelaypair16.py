"""First sampled aligned contact after a kill, plus a common 250 ms wait."""

import numpy as np
import pandas as pd
from crocoitefeedray16 import FILE, OFF, ROOT
from history16 import OUT, development
from recoverfield16 import degrees
from worldpreaim16 import fit


def triggers():
    meta = development()[0]
    parts = []
    for (series, demo), ids in meta.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            assert np.isin(z["r"], ids).all()
            parts.append([z[key] for key in ["r", "t", "p", "w", "remaining", "plant", "x"]])
    r, t, k, v, end, plant, x = [np.concatenate(a) for a in zip(*parts, strict=True)]
    with np.load(FILE) as z:
        for key, val in zip(["r", "t", "p", "w"], [r, t, k, v], strict=True):
            np.testing.assert_array_equal(z[key], val)
        view = z["view"][:, z["hs"] >= 0]
        np.testing.assert_array_equal(z["hs"][z["hs"] >= 0], np.arange(0, 33, 8))
    x = x[:, OFF >= 0]
    n = len(r)
    ix = np.arange(n)
    live = x[:, :, :, 5] > 0
    clear = view & (x[:, :, :, 14, None] < 0.1)
    aim = degrees(x.reshape(-1, 10, 15)).reshape(n, 5, 10, 10)
    aligned = clear[ix, :, :, k] & (aim[ix, :, :, k] <= 15)
    first = aligned[:, :3].any(2)
    h = first.argmax(1)
    ok = first.any(1) & (end > 8 * h) & (plant > t + 8 * h) & live[ix, h, k] & ~live[ix, h, v]
    # Take one qualifying trigger per round before testing survival.
    order = np.lexsort((ix, t, t + h * 8, r))
    eligible = order[ok[order]]
    a = eligible[np.unique(r[eligible], return_index=True)[1]]
    return meta, r, t, k, end, plant, x, live, clear, aim, aligned, h, a


def observations():
    meta, r, t, k, end, plant, x, live, clear, aim, aligned, h, a = triggers()
    j = h[a] + 2
    b = (end[a] > 8 * j) & (plant[a] > t[a] + 8 * j) & live[a, j, k[a]]
    print("early end or plant", sum((end[a] <= 8 * j) | (plant[a] <= t[a] + 8 * j)))
    print("trigger, early killer death or exit, retained", len(a), sum(~b), b.sum())
    a = a[b]
    h = h[a]
    j = h + 2
    actor = k[a]
    group = live[a, j] & (np.arange(10) // 5 != actor[:, None] // 5)
    initial = aligned[a, h]
    halfway = aligned[a, h + 1]
    last = aligned[a, j]
    immediate = initial.sum(1) >= 2
    staggered = ~immediate & ((initial | halfway | last).sum(1) >= 2)
    simultaneous = last.sum(1) >= 2
    print("immediate, staggered, simultaneous at read", immediate.sum(), staggered.sum(), simultaneous.sum())
    stamp = t[a] + 8 * j
    d = meta.iloc[r[a]].reset_index(drop=True)
    u = np.arange(len(a))
    fire = np.zeros_like(group, float)
    delay = np.full(len(a), 999)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    for l, key in enumerate(r[a]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, w, gun, kind, _ = log[lo:hi].T
        dt = tick - stamp[l]
        recent = (dt <= 0) & (dt > -32) & (kind == 2) & (gun == 1) & (p >= 0) & (p < 10)
        np.maximum.at(fire[l], p[recent], np.exp(dt[recent] / 16))
        trade = (
            (dt > 0)
            & (dt <= 64)
            & (kind == 1)
            & (gun == 1)
            & (w == actor[l])
            & (p >= 0)
            & (p < 10)
            & (p // 5 != actor[l] // 5)
        )
        delay[l] = dt[trade].min(initial=999)

    def summary(m):
        access = clear[a, m, :, actor]
        q = access * np.exp(-aim[a, m, :, actor] / 16)
        reverse = clear[a, m, actor, :] * np.exp(-aim[a, m, actor, :] / 16)
        pos = x[a, m]
        dist = np.linalg.norm(pos[:, :, :3] - pos[u, actor, None, :3], axis=2)
        rivals = live[a, m] & (np.arange(10) // 5 != actor[:, None] // 5)
        return np.c_[
            q.max(1), reverse.max(1), (rivals * np.exp(-dist / 600)).max(1), access.sum(1) / 4, pos[u, actor, 5] / 100
        ]

    base = np.c_[
        np.ones(len(a)),
        actor < 5,
        h / 2,
        summary(h),
        summary(j),
        group.sum(1) / 5,
        live[a, j].sum(1) / 10,
        fire[u, actor],
        (group * fire).max(1),
    ]
    pair = np.c_[simultaneous, np.sort(clear[a, j, :, actor] * np.exp(-aim[a, j, :, actor] / 16), axis=1)[:, -2]]
    timing = np.c_[immediate, staggered, (initial & last).any(1)]
    for mask in [group, live[a, j] & ~group]:
        base = np.c_[base, (mask * x[a, j, :, 5]).sum(1) / 500, (mask * x[a, j, :, 7]).sum(1) / 25000]
    return d, base, pair, timing, delay, actor


def run():
    d, base, pair, timing, delay, k = observations()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(d)))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        splits = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            splits.append((tr, te))
        for task, y in [("return", delay <= 64), ("win", d.win.to_numpy() == (k < 5))]:
            for name, z in [
                ("base", base),
                ("pair", np.c_[base, pair]),
                ("persist", np.c_[base, pair, timing[:, 2]]),
                ("arrival", np.c_[base, pair, timing[:, :2]]),
                ("timing", np.c_[base, pair, timing]),
            ]:
                p = fit(z, y, None, s, masks=splits)
                loss = (p - y) ** 2
                if name == "base":
                    ref = loss
                diff = loss - ref
                lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
                call = p >= 0.5
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        n=len(d),
                        events=y.sum(),
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        calls=sum(call),
                        expected=p[call].sum(),
                        hits=sum(call & y),
                        false20=20 * sum(call & ~y) / len(d),
                        lead=np.median(delay[call & y]) if task == "return" and (call & y).any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaypair16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
