"""Conditional diagnostic given the identity of the first enemy kill within 3s.
Predict the next kill strictly within (0,2] s by each live teammate against
that same killer. No audio receipts. Only cutoff features, no future timing.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from forkmix16 import OUT, development, fit, folds, interval, load_forecasts
from social16 import peer_index


def design(h):
    out = np.load(OUT / "outcomes-local.npz")
    ticks = np.where(out["when"] > 0, out["when"], 999)
    who = out["who"]
    order = ticks.argsort(1)
    f, s, t = np.sort(ticks, axis=1)[:, :3].T
    victim = order[:, 0]
    killer = who[np.arange(len(h)), victim]
    live = h[:, -1, :, 5] > 0
    keep = (
        (f <= 192)
        & (f < s)
        & (killer >= 0)
        & (killer // 5 != victim // 5)
        & live[np.arange(len(h)), killer.clip(min=0)]
    )
    allies = live & (np.arange(10) // 5 == victim[:, None] // 5) & (np.arange(10) != victim[:, None])
    ix = np.flatnonzero(keep & allies.any(1))
    row, j = np.where(allies[ix])
    r = ix[row]
    k = killer[r]
    v = victim[r]
    y = (order[r, 1] == k) & (s[r] < t[r]) & (s[r] - f[r] <= 128) & (who[r, k] == j)
    state = h[:, -1]
    ang = degrees(state)[r, j, k]
    aim = np.exp(-ang / 20)
    dist = np.linalg.norm(state[r, j, :3] - state[r, k, :3], axis=1)
    near = np.exp(-dist / 700)
    support = np.linalg.norm(state[r, j, :3] - state[r, v, :3], axis=1)
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -1, j, k]
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[r, -1, j].T
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    data = np.load(OUT / "demosound-local.npz")
    step = data["events"][r, -4:, k, 1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, :, k]
    pos = h[r, -5:, j, :3]
    origin = h[r, -4:, k, :3]
    location = pos[:, 1:] + (pos[:, :-1] - pos[:, 1:]) * step[..., 1:2] / 32
    gap = np.linalg.norm(location - step[..., 3:], axis=2)
    inside = (step[..., 0] > 0) & (gap <= step[..., 2]) & (step[..., 2] > 0)
    gun = (fire > 0) * np.exp(-np.linalg.norm(pos[:, 1:] - origin, axis=2) / 1200)
    recency = np.exp(np.arange(-3, 1) / 2)
    a = (inside * recency).max(1)
    b = (gun * recency).max(1)
    base = np.c_[
        allies[r].sum(1),
        j // 5,
        state[r, j, 5] / 100,
        state[r, k, 5] / 100,
        aim,
        near,
        near * aim,
        ang / 180,
        np.exp(-support / 700),
        sight,
        ready,
        ready * near,
        dist / 2000,
        data["available"][r],
        (step[..., 0] > 0).any(1),
        (fire > 0).any(1),
    ]
    index = np.full_like(live, -1, dtype=int)
    index[r, j] = np.arange(len(r))
    other = index[r, peer_index(allies)[r, j]]
    np.testing.assert_array_equal(np.sort(other), np.arange(len(r)))
    np.testing.assert_array_equal(row[other], row)

    def signal(cue):
        return np.c_[cue, cue * aim, cue * ready]

    x = dict(
        base=base,
        step=np.c_[base, signal(a)],
        gun=np.c_[base, signal(b)],
        both=np.c_[base, signal(a), signal(b)],
        rotated=np.c_[base, signal(a[other]), signal(b[other])],
    )
    return ix, row, y, x, other != np.arange(len(r)), (a > 0), (b > 0)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, row, y, x, multi, steps, gun = design(h)
    r = ix[row]
    sel = r < len(dev)
    results = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in x}
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(r, tr)
            test = np.flatnonzero(np.isin(r, te))
            if len(test):
                for k, z in x.items():
                    pred[k][test] = fit(z, y, train, test)
        for scope, mask in [("all", sel), ("choice", sel & multi)]:
            ids, groups = np.unique(r[mask], return_inverse=True)
            frame = dev.iloc[ids]
            w = np.ones(len(ids)) / len(ids)

            def total(z, groups=groups):
                return np.bincount(groups, weights=z)

            truth = total(y[mask])
            assert truth.max() == 1
            losses = {}
            for k, p in pred.items():
                q = p[mask]
                assert np.isfinite(q).all()
                losses[k] = dict(actor=total((q - y[mask]) ** 2), trade=(total(q).clip(0, 1) - truth) ** 2)
            for ref, name in [("base", "step"), ("base", "gun"), ("base", "both"), ("rotated", "both")]:
                for task, u in losses[ref].items():
                    v = losses[name][task]
                    results.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            events=len(ids),
                            trades=int(truth.sum()),
                            step_trades=(steps & mask & y).sum(),
                            gun_trades=(gun & mask & y).sum(),
                            control=ref,
                            model=name,
                            reference=w @ u,
                            brier=w @ v,
                            **interval(frame, w, u - v),
                        )
                    )
    df = pd.DataFrame(results)
    df.to_csv(OUT / "replysound.csv", index=False)
    print(df[df.scope == "choice"].to_string(index=False))
    print(df[(df.scope == "all") & (df.model == "both")].to_string(index=False))


if __name__ == "__main__":
    main()
