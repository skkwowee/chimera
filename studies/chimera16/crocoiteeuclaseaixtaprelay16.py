"""Control attacker-specific cues for recent team sight and total cue counts."""

from functools import partial

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteeuclaseaixtaporient16 import OUT, compare, features, folds, grid, prepare
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def augment(d, o, h, v, designs, target):
    u = o["u"][h]
    ticks = o["tick"][:, None] + np.arange(-31, 1)
    key = np.c_[o["r"].repeat(32), ticks.ravel()]
    unique, ix, rev = np.unique(key, axis=0, return_index=True, return_inverse=True)
    orig = ix // 32
    frame = o["x"][orig, ix % 32 + 1]
    pose = np.zeros((len(ix), 10, 14), "f")
    pose[:, :, :5] = frame[:, :, 2:7]
    pose[:, :, 5] = frame[:, :, 0]
    pose[:, :, 11] = frame[:, :, 7]
    r, tick = unique.T
    elapsed = o["elapsed"][orig] + ix % 32 - 31
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, elapsed / 64)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    duration, age, _, _ = clock(dict(r=r, tick=tick + 1), archive, 0)
    flash = (duration - age / 64).clip(0)
    angles = degrees(pose)
    idx = rev.reshape(ticks.shape)[h]
    a, b = u[:, None], v[:, None]
    gaze = angles[idx, a, b]
    np.testing.assert_allclose(gaze[:, -1], designs["base"][:, -5] * 90, atol=0.05)
    enemy = angles[idx, b, a]
    blind = flash[idx, a]
    ray = wall[idx, a, b]
    clear = ray & ~smoke[idx, a, b]
    visible = clear & (gaze < 50) & (blind < 0.1)
    ct = np.arange(5, 10)
    ally = ct != a
    loc = idx[:, :, None]
    geom = wall[loc, ct, b[:, :, None]] & ally[:, None, :]
    peer = geom & ~smoke[loc, ct, b[:, :, None]] & (flash[loc, ct] < 0.1)
    focus = angles[loc, ct, b[:, :, None]]
    peer_view = (peer & (focus < 50)).any((1, 2))
    no_ray = ~ray.any(1)
    isolated = no_ray & ~geom.any((1, 2))
    fields = np.c_[
        ray[:, 16:].mean(1),
        clear[:, 16:].mean(1),
        clear[:, -1],
        visible[:, 16:].any(1),
        blind[:, 16:].max(1).clip(0, 1),
        np.exp(-enemy[:, -1] / 15),
        (np.exp(-enemy[:, 16:] / 15) * clear[:, 16:]).max(1),
    ]
    history = np.c_[
        ray[:, :16].mean(1),
        visible[:, :16].any(1),
        geom.any((1, 2)),
        peer_view,
        (peer * np.exp(-focus / 15)).max((1, 2)),
    ]
    from fuseclock16 import rounds

    cue = np.zeros((len(ix), 5, 2), bool)
    for rid, start, _, _, e in rounds(d):
        rows = np.flatnonzero(r == rid)
        if len(rows):
            cue[rows] = e[tick[rows] - start, :5][:, :, [4, 6]]
    all_cues = cue[idx[:, 16:]].any(1) & ~cue[idx[:, :16]].any(1)
    fresh = designs["fresh"][:, -2:]
    np.testing.assert_array_equal(all_cues[np.arange(len(h)), v], fresh)
    total = all_cues.sum(1)
    vision = np.c_[designs["base"], fields, history]
    base = np.c_[vision, total]
    models = dict(
        vision=vision,
        base=base,
        fresh=np.c_[base, fresh],
        gun=np.c_[base, fresh[:, 0]],
        step=np.c_[base, fresh[:, 1]],
        wrong=np.c_[base, designs["swapped"][:, -2:]],
        end=np.c_[base, designs["ended"][:, -2:]],
    )
    groups = dict(
        all=h >= 0,
        no_ray=no_ray,
        isolated=isolated,
        peer=no_ray & peer_view,
        unseen=~visible.any(1) & ~peer_view,
        isolated_cue=isolated & fresh.any(1),
        multiple=isolated & ((frame[idx[:, -1], :5, 0] > 0).sum(1) > 1),
    )
    groups.update(
        no_shot=isolated & (total[:, 0] == 0),
        silent=isolated & (total.sum(1) == 0),
        isolated_step=isolated & fresh[:, 1].astype(bool),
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
                [("fresh", tag) for tag in ["base", "vision", "wrong", "end", "gun", "step"]],
                ["turn20", "align15"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtaprelay.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
