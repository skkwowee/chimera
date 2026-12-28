"""At-kill static rays, smoke and flash controls for the next directed kill. Development only."""

from functools import partial

import numpy as np
from competition16 import degrees
from gapcorner16 import paths
from recoverfield16 import OUT, rays
from worldkillpose16 import main, pose, trigger


def elapsed(d, r, tick):
    frame = d.iloc[r].reset_index(drop=True)
    start = np.zeros(len(r), int)
    for (series, demo), ids in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as z:
            bounds = z["rounds"][frame.iloc[ids]["round"].to_numpy() - 1]
        start[ids] = bounds[:, 0]
        assert (tick[ids] <= bounds[:, 1]).all()
    assert (tick > start).all()
    # Single frame per call. The smoke helper expects regular 32-tick gaps otherwise.
    return frame, tick - start


def visibility(d, r, q, tick, current, prior, past, matched, peer, u, i, j, bank, base):
    frame, age = elapsed(d, r, tick)
    wall, smoke = rays(frame, current, age / 64)
    old, fog = rays(frame, prior, (age - 1) / 64)
    clear = wall & ~smoke
    ready = clear & (current[:, :, 14, None] < 0.1)
    previous = old & ~fog & (prior[:, :, 14, None] < 0.1)
    aligned = np.exp(-degrees(current) / 16)

    def replace(mask, template="exact", aim=aligned):
        z = bank[template].copy()
        m = matched[u]
        for a, b, col, weight in [(i, j, 17, 20), (j, i, 18, 21)]:
            line = mask[u, a, b]
            z[m, col] = line[m]
            z[m, weight] = (line * aim[u, a, b])[m]
        np.testing.assert_array_equal(z[~m], bank[template][~m])
        return z

    # Substitute a live teammate target for the ray only; retain actual aim error.
    swapped = (
        wall[q[:, None, None], np.arange(10)[None, :, None], peer[:, None, :]]
        & ~smoke
        & (current[:, :, 14, None] < 0.1)
    )
    noflash = wall & (current[:, :, 14, None] < 0.1)
    out = {key: bank[key] for key in ["exact", "refresh", "updated", "frozen"]}
    out.update(
        wall=replace(wall),
        smoke=replace(clear),
        flash=replace(noflash),
        full=replace(ready),
        previous=replace(previous, "prior", np.exp(-degrees(prior) / 16)),
        stale=replace(previous),
        peer=replace(swapped),
    )
    tests = [("full", key) for key in ["exact", "refresh", "wall", "smoke", "flash", "previous", "stale", "peer"]] + [
        ("smoke", "wall"),
        ("wall", "exact"),
    ]
    values = [("full", "direct"), ("full", "exact"), ("full", "wall")]
    summary = np.zeros((len(q), 4))
    np.maximum.at(summary, u, out["full"][:, [17, 18, 20, 21]])
    for key, mask in [
        ("open", wall),
        ("smoked", wall & smoke),
        ("flash", clear & ~ready),
        ("changed", ready != previous),
    ]:
        keep = mask[u, i, j] & matched[u]
        print(key, keep.sum(), len(np.unique(u[keep])), flush=True)
    row, src, dst, options = paths(frame, current, past)
    index = np.full(wall.shape, -1)
    index[row, src, dst] = np.arange(len(row))
    edge = index[u, i, j]
    assert (edge >= 0).all()
    for name, mode in [("motion", 0), ("reverse", 1), ("transfer", 2)]:
        v = options[edge, mode, :, 2].mean(1)
        design = out["full"].copy()
        m = matched[u]
        design[m, 30] = v[m]
        design[m, 31] = (v * aligned[u, i, j])[m]
        out[name] = design
    tests.extend([("motion", key) for key in ("full", "refresh", "reverse", "transfer")])
    values.extend([("motion", "direct"), ("motion", "full")])
    projection = np.zeros((len(q), 2))
    np.maximum.at(projection, u, out["motion"][:, 30:32])
    return out, np.c_[base, summary, projection], tests, values


if __name__ == "__main__":
    main(partial(trigger, pose=partial(pose, extension=visibility), output="worldkillrays16"), edges=True)
