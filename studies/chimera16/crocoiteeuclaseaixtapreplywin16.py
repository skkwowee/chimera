"""Forecast subsequent exchange and win from post-shot view changes."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapwide16 import OUT, compare, data, degrees, folds, grid, rays, rounds, sample
from crocoiteeuclaseloomlabel16 import events


def main(extra=None):
    b, d, src, n, _ = data()
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    r, elapsed, u, v, w, x, y, steps, err, valid = sample(d, True)
    with np.load(OUT / "fusekit-local.npz") as z:
        starts = dict(zip(z["r"], z["tick"] - np.rint(z["clock"] * 64).astype(int), strict=True))
    tick = np.array([starts[a] for a in r]) + elapsed + 32
    frame = np.zeros((len(r), 10, 8), "f")
    recent = np.zeros((len(r), 10), bool)
    for rid, start, _, f, e in rounds(d):
        ix = np.flatnonzero(r == rid)
        ix = ix[tick[ix] - start < len(f)]
        t = tick[ix] - start
        np.testing.assert_allclose(f[t - 32], x[ix, 2])
        frame[ix] = f[t]
        recent[ix] = e[t[:, None] + np.arange(-31, 1), :, 4].any(1)
    j = np.arange(len(r))
    keep = (frame[j, u, 0] > 0) & (frame[j, v, 0] > 0)
    assert valid[keep].all()
    # Select the lowest slot alternative eligible at the shot, regardless of its later status.
    ix = np.unique(np.c_[r, u], axis=0, return_index=True)[1]
    ix = ix[keep[ix]]
    r, u, v, x, elapsed, tick, frame, recent, err = [a[ix] for a in [r, u, v, x, elapsed, tick, frame, recent, err]]
    j = np.arange(len(r))
    pose = np.zeros((len(j), 10, 14), "f")
    pose[:, :, :5] = frame[:, :, 2:7]
    pose[:, :, 5] = frame[:, :, 0]
    pose[:, :, 11] = frame[:, :, 7]
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, (elapsed + 32) / 64)
    clear = wall & ~smoke
    view = degrees(pose)
    bank = events()
    bank = bank[:, np.argsort(bank[0], kind="stable")]
    labels = []
    for rid, t, l, s in zip(r, tick, u, v, strict=True):
        lo, hi = np.searchsorted(bank[0], [rid, rid + 1])
        _, et, actor, victim, gun, kind, dmg = bank[:, lo:hi]
        mask = (et > t) & (et <= t + 128)
        damage = mask & (kind == 0) & (gun == 1) & (dmg > 0)
        labels.append(
            [
                (damage & (actor == l) & (victim == s)).any(),
                (damage & (actor == s) & (victim == l)).any(),
                (mask & (kind == 1) & (victim == l)).any(),
            ]
        )
    win = np.where(u < 5, d.win.to_numpy()[r], 1 - d.win.to_numpy()[r])
    target = np.c_[labels, win].astype(float)
    hp = frame[:, :, 0] / 100

    def counts(a):
        return a.reshape(len(r), 2, 5).sum(2)

    dist = np.linalg.norm(frame[j, u, 2:5] - frame[j, v, 2:5], axis=1)
    speed = np.linalg.norm(frame[:, :, 2:5] - x[:, 2, :, 2:5], axis=2) / 128
    base = np.c_[
        u // 5,
        counts(hp),
        counts(hp > 0),
        hp[j, u],
        hp[j, v],
        np.log1p(dist),
        clear[j, u, v],
        clear[j, v, u],
        np.exp(-view[j, v, u] / 15),
        speed[j, u],
        speed[j, v],
        recent[j, u],
        recent[j, v],
        x[j, 2, u, 0] > frame[j, u, 0],
        x[j, 2, v, 0] > frame[j, v, 0],
        err[:, 16, 0] / 90,
        (err[:, 8, 0] - err[:, 16, 0]) / 45,
    ]

    def change(a):
        lo = err[:, 17:, a].min(1)
        return np.c_[(err[:, 16, a] - err[:, -1, a]) / 90, np.exp(-lo / 15), lo <= 15]

    aim = np.c_[base, np.exp(-view[j, u, v] / 15), view[j, u, v] / 90]
    if extra is not None:
        return extra(
            b,
            d,
            np.array([lookup[c] for c in code[r]]),
            r,
            tick,
            u,
            v,
            frame,
            recent,
            clear,
            wall,
            view,
            bank,
            aim,
            target,
            x,
        )
    designs = dict(
        base=base, turn=np.c_[base, change(0)], wrong=np.c_[base, change(1)], aim=aim, full=np.c_[aim, change(0)]
    )
    print(len(r), len(np.unique(r)), target.sum(0), flush=True)
    rows = []
    for k, tr, te in folds(b, np.array([lookup[c] for c in code[r]])):
        assert not tr[te, j].any()
        weights = tr / np.bincount(r)[r]
        errors = {}
        for name, z in designs.items():
            pen = np.full((len(tr), z.shape[1] + 1), 10.0)
            pen[:, :8] = 2
            p = np.stack([grid(z, label * 0.998 + 0.001, weights, pen)[te, j] for label in target.T], 1)
            errors[name] = (p - target) ** 2
        pairs = [("turn", "base"), ("turn", "wrong"), ("aim", "base"), ("full", "aim")]
        for scope, take in dict(all=j >= 0, blocked=~wall[j, u, v], quiet=~recent[j, u]).items():
            compare(rows, d, r, take, 32, scope, k[:-1], errors, pairs, ["reply", "incoming", "death", "win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapreplywin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
