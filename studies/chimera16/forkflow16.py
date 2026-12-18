"""Freeze either side or move both sides before testing projected sight lines."""

import numpy as np
from firstrike16 import I, J
from forkangle16 import Angles
from history16 import DEST, OUT, development
from risknav16 import centers
from sight16 import clear
from social16 import peer_index


def viewport(x, d):
    y, p = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    c, s = np.cos(y), np.sin(y)
    f = np.stack([c * np.cos(p), s * np.cos(p), -np.sin(p)], -1)
    side = np.stack([-s, c, np.zeros_like(c)], -1)

    def dot(v):
        return (v[..., None, None, :] * d).sum(-1)

    fw = dot(f)
    return fw, abs(dot(side)), abs(dot(np.cross(f, side)))


def main():
    d, h, _, _ = development()
    ids = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    smoke = centers(d, h)
    flash = np.load(OUT / "pastview-local.npz")["flash"][:, -1] > 0
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, :, 2] > 0
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    flags = np.zeros((len(d), 50, 4, 3, 3), bool)
    for name, rows in d.iloc[ids].groupby("map").indices.items():
        scene = Angles(name, None)
        ix = ids[rows]
        x = h[ix, -1]
        live = x[:, :, 5] > 0
        peer = peer_index(live)
        valid = live[:, I] & live[:, J]
        eye = x[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * x[:, :, 11]
        body = x[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * x[:, :, 11]
        step = x[:, :, :3] - h[ix, -2, :, :3]
        step[:, :, 2] = 0
        length = np.linalg.norm(step, axis=2)
        step *= np.minimum(1, 125 / length.clip(min=1))[:, :, None]

        def advance(sign, eye=eye, body=body, live=live, length=length, step=step, scene=scene):
            shift = np.zeros_like(step)
            moving = live & (length > 0)
            samples = []
            for _ in range(3):
                nxt = shift + sign * step
                for point in (eye, body):
                    if moving.any():
                        moving[moving] = clear(scene.scene, (point + shift)[moving], (point + nxt)[moving])
                shift[moving] = nxt[moving]
                samples.append(shift.copy())
            return np.stack(samples, 2)

        pos, neg = advance(1), advance(-1)
        zero = np.zeros_like(pos)
        start = eye[:, I, None, None] + np.stack([zero, pos, pos, neg], 2)[:, I]
        end = body[:, J, None, None] + np.stack([pos, zero, pos, neg], 2)[:, J]
        delta = end - start
        wall = np.zeros(delta.shape[:-1], bool)
        wall[valid] = clear(scene.scene, start[valid].reshape(-1, 3), end[valid].reshape(-1, 3)).reshape(-1, 4, 3)
        for k, (sign, i, j) in enumerate([(0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 1, 1)]):
            np.testing.assert_array_equal(wall[:, :, k], grid[ix, :, sign, :, i, j])
        visible = wall & ~flash[ix][:, I, None, None]
        scale = np.array([144, 144, 100])
        for i, r in enumerate(ix):
            for pt in smoke[r]:
                offset = (np.asarray(pt) + [0, 0, 60] - start[i]) / scale
                v = delta[i] / scale
                t = ((offset * v).sum(-1) / (v * v).sum(-1).clip(min=1e-12)).clip(0, 1)
                visible[i] &= ((offset - v * t[..., None]) ** 2).sum(-1) > 1
        flags[ix, ..., 0] = wall
        sc = scope[ix][:, I, None, None]
        for k, state in enumerate([x[:, I], x[np.arange(len(ix))[:, None], peer[:, I]]], 1):
            fw, w, u = viewport(state, delta)
            flags[ix, ..., k] = visible & (w < fw * np.where(sc, 0.45, 4 / 3)) & (u < fw * np.where(sc, 0.3, 0.75))
        print(name, flush=True)
    np.save(OUT / "forkflow-local.npy", flags)


if __name__ == "__main__":
    main()
