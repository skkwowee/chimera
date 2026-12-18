"""Add cutoff-safe directional turns after step onsets to the first-pair model."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fallpair16 import I, J, fit, labels, pair_inputs
from history16 import OUT, development, folds, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene
from social16 import peer_index


def wrap(v):
    return (v + 180) % 360 - 180


def build(d, h, n):
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    available = np.load(OUT / "demosound-local.npz")["available"]
    onset = np.zeros((len(d), 10, 5), "f")
    pose = np.zeros((len(d), 10, 4, 10, 6), "f")
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            onset[ix] = z["onset"]
            pose[ix] = z["pose"]
    assert not onset[~available].any()
    eligible = valid & (onset[:, J, 0] > 0)
    row, col = np.where(eligible)
    a, b = I[col], J[col]
    src = pose[row, b, :, b]
    dst = pose[row, b, :, a]
    ok = (src[:, :, 0] > 0).all(1) & (dst[:, :, 0] > 0).all(1)
    row, col, a, b, src, dst = [v[ok] for v in (row, col, a, b, src, dst)]
    lag, radius = onset[row, b, :2].T
    assert ((lag >= 33) & (lag <= 128)).all()
    delta = onset[row, b, 2:] - dst[:, 1, 1:4]
    dist = np.linalg.norm(delta, axis=1)
    theta = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    err = wrap(theta[:, None] - dst[:, :, 4])
    blocked = np.zeros(len(row), bool)
    for name, idx in d.groupby("map").indices.items():
        m = np.isin(row, idx)
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        eye = dst[m, 1, 1:4].copy()
        eye[:, 2] += 64 - 18 * dst[m, 1, 5]
        body = src[m, 1, 1:4].copy()
        body[:, 2] += 45 - 14 * src[m, 1, 5]
        head = src[m, 1, 1:4].copy()
        head[:, 2] += 64 - 18 * src[m, 1, 5]
        v = body - eye
        off = np.c_[-v[:, 1], v[:, 0], np.zeros(len(v))]
        off *= 12 / np.linalg.norm(off, axis=1, keepdims=True).clip(min=1)
        blocked[m] = ~np.logical_or.reduce([clear(scene, eye, p) for p in (body, head, body + off, body - off)])
        del mesh, scene, tri
    inside = dist <= radius
    hidden = inside & blocked

    def scatter(*cols):
        z = np.zeros((*valid.shape, len(cols)), dtype="f")
        z[row, col] = np.column_stack(cols)
        return z

    core = scatter(np.ones(len(row)), inside, hidden, np.exp(-dist / 700), lag / 128, np.cos(np.deg2rad(err[:, 1])))

    def reaction(i, j, err=err):
        gain = (abs(err[:, i]) - abs(err[:, j])).clip(-90, 90) / 90
        return scatter(gain * inside, gain * hidden, (gain > 0.15) * hidden, gain * (~inside))

    actual = reaction(1, 3)
    before = reaction(0, 1)
    peer = peer_index(live)
    # At the same onset, use the bearing to a different live enemy where possible.
    alt = pose[row, b, 1, peer[row, b]]
    delta2 = alt[:, 1:4] - dst[:, 1, 1:4]
    theta2 = np.rad2deg(np.arctan2(delta2[:, 1], delta2[:, 0]))
    same = (peer[row, b] == b) | (alt[:, 0] <= 0)
    theta2[same] = theta[same]
    bearing = reaction(1, 3, wrap(theta2[:, None] - dst[:, :, 4]))
    swap = np.take_along_axis(actual, (I * 5 + peer[:, J] % 5)[..., None], 1)
    np.testing.assert_allclose(swap.sum(1), actual.sum(1), atol=1e-5)
    rev = J * 5 + I % 5

    def both(z):
        return np.dstack([z, z[:, rev]])

    for tag, k in [("scored", row < n), ("extra", row >= n)]:
        print(tag, k.sum(), inside[k].sum(), hidden[k].sum(), flush=True)
    np.savez(
        OUT / "pulsefeatures-local.npz",
        valid=valid,
        core=both(core),
        actual=both(actual),
        before=both(before),
        swap=both(swap),
        bearing=both(bearing),
    )
    pd.DataFrame(
        [
            dict(
                rows=n,
                available=available[:n].sum(),
                eligible=eligible[:n].sum(),
                complete=(row < n).sum(),
                inside=inside[row < n].sum(),
                hidden=hidden[row < n].sum(),
                windows=np.unique(row[(row < n) & hidden]).size,
            )
        ]
    ).to_csv(OUT / "pulsecoverage.csv", index=False)


def main():
    import sys

    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    if "--extract" in sys.argv:
        build(d, h, n)
        return
    valid, common, rich, _ = pair_inputs(d, h)
    y = labels(valid)
    z = np.load(OUT / "pulsefeatures-local.npz")
    np.testing.assert_array_equal(z["valid"], valid)
    core = np.dstack([common, rich, z["core"]]).astype("f")
    mask = torch.as_tensor(valid, device="cuda")
    target = torch.as_tensor(y.argmax(1), device="cuda")
    for split in ("teams", "maps"):
        results = {}
        for key in ("cue", "actual", "before", "swap", "bearing"):
            x = torch.as_tensor(core if key == "cue" else np.dstack([core, z[key]]), device="cuda")
            p = np.full((n, 50), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[y[tr].any(1)]
                assert not np.intersect1d(tr, te).size
                p[te] = fit(x, mask, target, tr.copy(), te.copy())
            p[~valid[:n]] = 0
            p /= p.sum(1, keepdims=True)
            np.testing.assert_allclose(p.sum(1), 1)
            results[key] = p
            print(split, key, flush=True)
        np.savez(OUT / f"pulsepair-{split}-local.npz", **results)


if __name__ == "__main__":
    main()
