"""Immediate and delayed trade forecasts with one shared deadline."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypair16 import OUT, fit, triggers


def readout(extension=None, *, geometry=False):
    meta, r, t, k, end, plant, x, live, clear, aim, _, h, a = triggers()
    n = len(a)
    assert n == 666 and np.unique(r[a]).size == n
    d = meta.iloc[r[a]].reset_index(drop=True)
    actor = k[a]
    clock = t[a] + 8 * h[a]
    u = np.arange(n)
    late = h[a] + 2
    eligible = (end[a] > 8 * late) & (plant[a] > t[a] + 8 * late) & live[a, late, actor]
    delay = np.full(n, 999)
    fire = np.zeros((2, n, 10))
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    for l, key in enumerate(r[a]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, w, gun, kind, _ = log[lo:hi].T
        dt = tick - clock[l]
        for j in [0, 1]:
            lag = dt - 16 * j
            recent = (lag <= 0) & (lag > -32) & (kind == 2) & (gun == 1) & (p >= 0) & (p < 10)
            np.maximum.at(fire[j, l], p[recent], np.exp(lag[recent] / 16))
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
    assert not (eligible & (delay <= 16)).any()

    def at(j):
        m = h[a] + 2 * j
        pos = x[a, m]
        alive = live[a, m]
        rivals = alive & (np.arange(10) // 5 != actor[:, None] // 5)
        lines = clear[a, m, :, actor]
        focus = lines * np.exp(-aim[a, m, :, actor] / 16)
        reverse = clear[a, m, actor, :] * np.exp(-aim[a, m, actor, :] / 16)
        dist = np.linalg.norm(pos[:, :, :3] - pos[u, actor, None, :3], axis=2)
        best = focus.argmax(1)
        if not j:
            assert (focus.max(1) >= np.exp(-15 / 16) - 1e-6).all()

        def resources(mask):
            return np.c_[mask.sum(1) / 5, (pos[:, :, 5] * mask).sum(1) / 500, (pos[:, :, 7] * mask).sum(1) / 25000]

        base = np.c_[
            np.ones(n),
            actor < 5,
            h[a] / 2,
            focus.max(1),
            reverse.max(1),
            (rivals * np.exp(-dist / 600)).max(1),
            lines.sum(1) / 4,
            pos[u, actor, 5] / 100,
            fire[j, u, actor],
            (rivals * fire[j]).max(1),
            resources(rivals),
            resources(alive & ~rivals),
        ]
        second = np.sort(focus, axis=1)[:, -2]
        hard = (second >= np.exp(-15 / 16)).astype(float)

        def readiness(slot):
            active = focus.max(1) > 0
            return (
                np.c_[
                    pos[u, slot, 5] / 100,
                    pos[u, slot, 8] > 0,
                    pos[u, slot, 9],
                    fire[j, u, slot],
                    np.exp(-dist[u, slot] / 600),
                    reverse[u, slot],
                ]
                * active[:, None]
            )

        if extension is not None and j == 0:
            return extension(
                base,
                second,
                readiness(best),
                best,
                rivals,
                dist,
                clear[a, m, actor, :],
                aim[a, m, actor, :],
                pos[u, actor],
                log,
                r[a],
                clock,
                actor,
                *((pos, clear[a, m], aim[a, m]) if geometry else ()),
            )
        peer = rotate(rivals)[u, best]
        return dict(
            base=base,
            hard=np.c_[base, hard],
            soft=np.c_[base, second],
            equipment=np.c_[base, second, readiness(best)[:, :3]],
            fire=np.c_[base, second, readiness(best)[:, 3]],
            geometry=np.c_[base, second, readiness(best)[:, 4:]],
            ready=np.c_[base, second, readiness(best)],
            swapped=np.c_[base, second, readiness(peer)],
        )

    return d, actor, delay, eligible, at(0), at(1)


def run():
    d, k, delay, eligible, now, later = readout()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    print(
        "all, delayed, returns, through 16, delayed returns",
        len(d),
        eligible.sum(),
        sum(delay <= 64),
        sum(delay <= 16),
        sum(eligible & (delay <= 64)),
    )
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
            for wait, bank, keep in [(0, now, np.ones(len(d), bool)), (16, later, eligible)]:
                masks = [(tr & keep, te & keep) for tr, te in splits if (te & keep).any()]
                for name, z in bank.items():
                    p = fit(z, y, None, s, masks=masks)
                    assert np.array_equal(np.isfinite(p), keep)
                    loss = (p - y) ** 2
                    if name == "base":
                        ref = loss
                    diff = np.where(keep, loss - ref, 0)
                    boot = np.bincount(s, weights=diff)[sample].sum(1) / np.bincount(s, weights=keep)[sample].sum(1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    call = p >= 0.5
                    right = call & y
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            wait=wait,
                            model=name,
                            n=keep.sum(),
                            events=sum(y & keep),
                            brier=loss[keep].mean(),
                            delta=diff.sum() / keep.sum(),
                            low=lo,
                            high=hi,
                            calls=call.sum(),
                            expected=p[call].sum(),
                            hits=right.sum(),
                            early=sum(right & (delay - wait >= 16)) if task == "return" else np.nan,
                            false20=20 * sum(call & ~y) / len(d),
                            lead=np.median(delay[right] - wait) if task == "return" and right.any() else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    print(out[out.split == "series"].to_string(index=False))
    out.to_csv(OUT / "worldrelayinstant16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
