"""Next distinct damaging teammate after a unique nonlethal hit. Development only."""

import numpy as np
import pandas as pd
from crocoiteonairraw16 import OFF, ROOT
from recoverfield16 import degrees, rays
from worldteamtrade16 import OUT, joint, main, rotate


def cohort(frame, k, stop):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    records = []
    for j, (idx, t, plant) in enumerate(zip(frame.trigger_row, frame.trigger_tick, frame.trigger_plant, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, s, d, gun, kind, hp = log[lo:hi].T
        dt = tick - t
        ok = (dt > 32) & (dt <= stop[j]) & (tick < plant) & (gun == 1) & (s >= 0) & (s < 10) & (s // 5 != k[j] // 5)
        hit = ok & (kind == 0) & (d == k[j]) & (hp > 0)
        pre = hit & (dt < stop[j]) & (dt <= 224)
        if not pre.any():
            continue
        first = dt[pre].min()
        who = np.unique(s[pre & (dt == first)])
        if len(who) != 1:
            continue
        later = hit & (s != who[0]) & (dt > first) & (dt <= first + 128)
        src = 10
        lead = 0
        if later.any():
            next_tick = dt[later].min()
            actors = np.unique(s[later & (dt == next_tick)])
            if len(actors) == 1:
                src = actors[0]
                lead = next_tick - first
        records.append((j, first, who[0], src, lead))
    return np.array(records).T


def poses(frame, now, delay):
    x = now.copy()
    offset = np.full(len(x), 32)
    for (series, demo), ix in frame.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            r, t, data = z["r"], z["t"], z["x"]
            for j in ix:
                tick = frame.trigger_tick.iloc[j]
                anchor = np.flatnonzero((r == frame.trigger_row.iloc[j]) & (t <= tick + delay[j]))
                if not len(anchor):
                    continue
                stamps = t[anchor, None] + OFF - tick
                valid = (OFF >= 0) & (stamps > 32) & (stamps <= delay[j])
                if not valid.any():
                    continue
                a, b = np.unravel_index(np.where(valid, stamps, -1).argmax(), stamps.shape)
                candidate = data[anchor[a], b]
                if np.array_equal(candidate[:, 5] > 0, now[j, :, 5] > 0):
                    offset[j] = stamps[a, b]
                    x[j] = candidate
    assert (offset <= delay).all()
    return x, offset


def run(frame, k, stop, g, a, truth, models, now, age, *, audit=None):
    j, delay, who, actor, lead = cohort(frame, k, stop)
    assert len(j) == 1116
    use = np.bincount(g)[j] > 1
    j, delay, who, actor, lead = [v[use] for v in (j, delay, who, actor, lead)]
    assert len(j) == 1033
    d = frame.iloc[j].reset_index(drop=True)
    b = k[j]
    old = now[j]
    x, stamp = poses(d, old, delay)
    live = x[:, :, 5] > 0
    allowed = live & (np.arange(10) // 5 != b[:, None] // 5) & (np.arange(10) != who[:, None])
    r, i = np.where(allowed)
    peer = rotate(allowed)[r, i]
    assert allowed[r, peer].all()
    t = b[r]

    def geometry(pose, offset):
        wall, smoke = rays(d, pose, (age[j] - 32 + offset) / 64)
        access = wall & ~smoke & (pose[:, :, 14, None] < 0.1)
        aim = np.exp(-degrees(pose) / 16) * access
        return np.c_[access[r, i, t], aim[r, i, t], aim[r, t, i]]

    def near(v):
        return np.exp(-np.linalg.norm(x[r, i, :3] - x[r, v, :3], axis=1) / 600)

    base = np.c_[np.ones(len(i)), near(t), near(who[r]), x[r, i, 5] / 100, x[r, t, 5] / 100, (delay - stamp)[r] / 32]
    z = geometry(x, stamp)
    wrong = x.copy()
    wrong[r, i, 3:5] = x[r, peer, 3:5]
    bank = dict(
        base=base,
        access=np.c_[base, z[:, 0]],
        aim=np.c_[base, z],
        swap=np.c_[base, geometry(wrong, stamp)],
        stale=np.c_[base, geometry(old, 32)],
    )
    if audit is not None:
        return audit(d, b, stop[j], delay, age[j] - 32 + delay, who, actor, lead, x, r, i, bank)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    rows = []
    print("pose lag", np.quantile(delay - stamp, [0, 0.5, 0.9, 1]), (delay == stamp).sum(), flush=True)
    for horizon in (32, 64, 128):
        y = np.where(lead <= horizon, actor, 10)
        event = y < 10
        assert allowed[event, y[event]].all()
        for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
            losses = {}
            for name, mat in bank.items():
                p = joint(mat, r, i, y, series, fold)
                losses[name] = -np.log(p[np.arange(len(d)), y])
                for group, m in dict(all=np.ones(len(y), bool), choice=allowed.sum(1) > 1).items():
                    ref = "aim" if name in ("swap", "stale") else "base"
                    diff = losses[name] - losses[ref]
                    sums = np.bincount(ids, weights=m * diff)
                    count = np.bincount(ids, weights=m)
                    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    prob = 1 - p[:, 10]
                    call = (prob >= 0.25) & m
                    rows.append(
                        dict(
                            horizon=horizon,
                            split=split,
                            model=name,
                            ref=ref,
                            group=group,
                            n=m.sum(),
                            events=(event & m).sum(),
                            expected=prob[m].sum(),
                            brier=((prob[m] - event[m]) ** 2).mean(),
                            nll=losses[name][m].mean(),
                            delta=diff[m].mean(),
                            low=lo,
                            high=hi,
                            calls=call.sum(),
                            false=(call & ~event).sum(),
                            quarter=(call & event & (lead >= 16)).sum(),
                            actor=((p[:, :10].argmax(1) == y) & m).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "worldhitrelay16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)
