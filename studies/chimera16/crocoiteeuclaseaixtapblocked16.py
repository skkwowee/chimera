"""Condition recent cue tests on per-tick geometry and estimated flash."""

from functools import partial

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteeuclaseaixtaporient16 import OUT, compare, features, folds, grid, prepare
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def augment(d, o, h, v, designs, target):
    u = o["u"][h]
    ix = np.arange(len(h))
    pair = o["x"][h[:, None], np.arange(17, 33)[None, :]]
    pair = pair[ix[:, None, None], np.arange(16)[None, :, None], np.c_[u, v][:, None, :]].reshape(-1, 2, 8)
    pose = np.zeros((len(pair), 10, 14), "f")
    pose[:, :2, :5] = pair[:, :, 2:7]
    pose[:, :2, 5] = pair[:, :, 0]
    pose[:, :2, 11] = pair[:, :, 7]
    r = o["r"][h].repeat(16)
    tick = (o["tick"][h, None] + np.arange(-15, 1)).ravel()
    elapsed = (o["elapsed"][h, None] + np.arange(-15, 1)).ravel()
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, elapsed / 64)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    duration, age, _, _ = clock(dict(r=r, tick=tick + 1), archive, 0)
    flash = (duration - age / 64).clip(0)
    blind = flash[np.arange(len(r)), u.repeat(16)].reshape(-1, 16)
    angles = degrees(pose)
    gaze = angles[:, 0, 1].reshape(-1, 16)
    np.testing.assert_allclose(gaze[:, -1], designs["base"][:, -5] * 90, atol=0.05)
    assert (pair[:, :, 0] > 0).all()
    enemy = angles[:, 1, 0].reshape(-1, 16)
    open_ray = wall[:, 0, 1].reshape(-1, 16)
    screen = smoke[:, 0, 1].reshape(-1, 16)
    clear = open_ray & ~screen
    plausible = clear & (gaze < 50) & (blind < 0.1)
    blocked = ~open_ray.any(1)
    fields = np.c_[
        open_ray.mean(1),
        clear.mean(1),
        clear[:, -1],
        plausible.any(1),
        blind.max(1).clip(0, 1),
        np.exp(-enemy[:, -1] / 15),
        (np.exp(-enemy / 15) * clear).max(1),
    ]
    base = np.c_[designs["base"], fields]
    fresh = designs["fresh"][:, -2:]
    models = dict(
        base=base,
        fresh=np.c_[base, fresh],
        gun=np.c_[base, fresh[:, 0]],
        step=np.c_[base, fresh[:, 1]],
        wrong=np.c_[base, designs["swapped"][:, -2:]],
        end=np.c_[base, designs["ended"][:, -2:]],
    )
    groups = dict(
        all=h >= 0,
        blocked=blocked,
        open=~blocked,
        plausible=plausible.any(1),
        blocked_new=blocked & fresh.any(1),
        blocked_clean=blocked & (designs["base"][:, -1] == 0),
    )
    print([(k, m.sum(), fresh[m].sum(0), target[m, 1].sum()) for k, m in groups.items()], flush=True)
    return h, models, target, groups


def main():
    b, d, r, ids, lag, delay, y, pack, source = prepare(partial(features, extra=augment))
    h, z, target, groups = pack
    ix = ids[h]
    rr = r[ix]
    rows = []
    for k, tr, te in folds(b, source[ix]):
        assert not tr[te, np.arange(len(ix))].any()
        weights = tr / np.bincount(rr)[rr]
        errors = {}
        for name, x in z.items():
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            p = np.stack(
                [grid(x, label * 0.998 + 0.001, weights, pen)[te, np.arange(len(ix))] for label in target.T], 1
            )
            errors[name] = (p - target) ** 2
        for scope, m in groups.items():
            if len(np.unique(d.iloc[rr[m]].series)) < 10:
                continue
            compare(
                rows,
                d,
                rr,
                m,
                0,
                scope,
                k[:-1],
                errors,
                [("fresh", tag) for tag in ["base", "wrong", "end", "gun", "step"]],
                ["turn20", "align15"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapblocked.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
