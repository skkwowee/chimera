"""Replay-only audit of helper ranking conditional on already-known injury.

Fresh excludes sampled living helpers firing/hitting any opponent and being
hit by the injurer in -32..-1, plus same-tick fire and exchanges with injurer.
Other sources of incoming damage and victim activity are not excluded.
Eligibility requires the round to reach the later sampled cutoff.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts


def main():
    d, _, _, _ = development()
    n = len(load_forecasts()[0])
    z = np.load(OUT / "retaliate-local.npz")
    ev = z["event"]
    r, v = np.where((ev[..., 0] > 0) & (ev[..., 5] == 0))
    use = r < n
    ids = np.flatnonzero(use)
    r, v = r[use], v[use]
    age, s = ev[r, v, :2].T
    tick = d.seconds.to_numpy()[r] * 64 - age
    t = 15 - age // 8
    lead = 8 * (16 - t) - age
    assert ((lead >= 1) & (lead <= 8) & (age > 32) & (age <= 96)).all()
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    repair = np.zeros(len(r), bool)
    for u in (t, t - 1):
        repair |= (fine[r, u] != pose[r, u]).any((1, 2))
    j = np.arange(10)
    pool = (fine[r, t, :, 5] > 0) & (j // 5 == v[:, None] // 5) & (j != v[:, None])
    a = z["answer"][r, v]
    b = z["race"][r, v]
    prior = ((a[:, :, 3:6] > 0).any(2) | (b[:, :, 2] > 0)) & pool
    same = ((a[:, :, 6:] > 0).any(2) | (b[:, :, 3] > 0)) & pool
    multi = pool.sum(1) >= 2
    fresh = multi & ~prior.any(1) & ~same.any(1)

    def first(x):
        return np.where(pool & (x > 0), x, 33)

    delay = first(a[:, :, 1])
    lag = delay.min(1)
    opposite = first(b[:, :, 1]).min(1)
    win = lag < opposite
    assert fresh.sum() == 1049 and (fresh & win).sum() == 45
    g = d.iloc[r]
    rd = g.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    demo = g.groupby(["series", "demo"]).ngroup().to_numpy()
    series = g.series.to_numpy()
    k, m = np.where(pool)
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"allyduel-{split}-local.npz")
        for key, val in dict(e=r[k], idx=ids[k], k=m).items():
            np.testing.assert_array_equal(pred[key], val)
        tested = np.zeros(len(d), int)
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            if split == "maps":
                assert not set(d["map"].iloc[tr]) & set(d["map"].iloc[te])
            tested[te] += 1
        assert (tested[r] == 1).all()
        p = np.full(pool.shape, -1.0)
        p[k, m] = pred["line"][:, 1]
        best = p.argmax(1)
        correct = win & (delay[np.arange(len(r)), best] == lag)
        for group, mask in dict(
            multiple=multi,
            no_prior=multi & ~prior.any(1),
            fresh=fresh,
            positives=fresh & win,
            late=fresh & win & (lag > 8),
            early=fresh & win & (lag <= 8),
        ).items():
            i = np.flatnonzero(mask)
            overlap = 0
            for u in np.unique(rd[i]):
                times = np.sort(tick[i[rd[i] == u]])
                overlap += np.sum(np.diff(times) <= 32)
            rows.append(
                dict(
                    split=split,
                    group=group,
                    events=len(i),
                    rounds=np.unique(rd[i]).size,
                    demos=np.unique(demo[i]).size,
                    series=np.unique(series[i]).size,
                    overlap32=overlap,
                    prior=prior[i].any(1).sum(),
                    same=same[i].any(1).sum(),
                    repaired=repair[i].sum(),
                    min_pose=lead[i].min(),
                    max_pose=lead[i].max(),
                    unique_impact=len(set(zip(rd[i], tick[i], v[i], strict=True))),
                    unique_return=len(
                        set(zip(rd[i[win[i]]], tick[i[win[i]]] + lag[i[win[i]]], s[i[win[i]]], strict=True))
                    ),
                    ally=win[i].sum(),
                    top=correct[i].sum(),
                    incoming=(lag[i] > opposite[i]).sum(),
                    both_tie=((lag[i] == opposite[i]) & (lag[i] < 33)).sum(),
                    helper_tie=((delay[i] == lag[i, None]).sum(1)[win[i]] > 1).sum(),
                    score_tie=((p[i] == p[i].max(1)[:, None]).sum(1) > 1).sum(),
                    mean_random=(1 / pool[i].sum(1)[win[i]]).mean(),
                    median_lag=np.median(lag[i][win[i]]),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allyaudit.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
