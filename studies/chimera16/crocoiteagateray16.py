"""Move eyes at frozen +32 velocity. Later poses only label truth."""

from pathlib import Path

import numpy as np
from crocoiteonyxnet16 import FILE as OWNER
from crocoiteonyxray16 import FILE as RAY
from crocoiteonyxray16 import (
    OUT,
    ROOT,
    TriangleMesh,
    clear,
    clouds,
    cosine,
    development,
    eye,
    obscured,
    rtcore_scene,
    sample,
)

FILE = ROOT / "crocoiteagateray-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(RAY) as a, np.load(OWNER) as o, np.load(OUT / "exactgrid-local.npz") as e:
        s = o["s"]
        np.testing.assert_array_equal(s, a["s"])
        q, w = o["q"], o["w"]
        live = a["live"]
        lane = o["lane"]
        j = np.zeros(len(d), int)
        j[e["r"]] = np.arange(len(e["r"]))
        ix = j[z["r"][s]]
        x = e["x"][ix]
        np.testing.assert_allclose(x[:, 9], z["x"][s, 8])
        np.testing.assert_array_equal(e["tick"][ix], z["t"][s])
        truth = np.zeros((len(q), 10, 5), bool)
        future = np.zeros((len(q), 10, 4, 4, 3), "f")
        meta = d.iloc[z["r"][s]].reset_index(drop=True)
        sec = (z["t"][s] - z["start"][s]) / 64
        fog = clouds(meta.assign(seconds=sec + 0.5))
        later = clouds(meta.assign(seconds=sec + 1))
        for name, ids in meta.groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            i, u = np.where(np.isin(q, ids)[:, None] & live[q])
            r = q[i]
            dst = lane[i]
            now = x[r, 9, u]
            start = eye(now)
            np.testing.assert_array_equal(
                clear(scene, start, dst) & ~obscured(fog, r, start, dst), a["line"][r, 0, w[i], u]
            )
            obs = x[r, 10, u]
            alive = obs[:, 5] > 0
            wall = clear(scene, eye(obs), dst) & alive
            line = wall & ~obscured(later, r, eye(obs), dst)
            ready = line & (cosine(obs, dst) >= np.cos(np.pi / 4)) & (obs[:, 14] <= 0)
            truth[i, u] = np.c_[alive, wall, line, ready, obs[:, 14] > 0]
            for k, (h, sign) in enumerate(((7, 1), (7, -1), (6, 1), (4, 1))):
                old = z["x"][s[r], h, u]
                step = (now[:, :3] - old[:, :3]) * (sign * 8 / (32 - z["off"][h]))
                step[:, 2] = 0
                step *= np.minimum(1, 32 / np.linalg.norm(step, axis=1, keepdims=True).clip(1))
                turn = ((now[:, 3:5] - old[:, 3:5] + 180) % 360 - 180) * (sign * 8 / (32 - z["off"][h]))
                turn = turn.clip(-25, 25)
                for col, t in enumerate((1, 2, 4, 6)):
                    v = now.copy()
                    v[:, :3] += step * t
                    end = eye(v)
                    permitted = clear(scene, start, end) | (np.linalg.norm(step, axis=1) < 0.01)
                    v[~permitted] = now[~permitted]
                    ray = clear(scene, eye(v), dst) & ~obscured(fog, r, eye(v), dst)
                    aim = cosine(v, dst)
                    v[:, 3:5] += turn * min(t, 2)
                    future[i, u, k, col] = np.c_[ray, aim, cosine(v, dst)]
            del mesh, scene, tri
            print(name, len(i), flush=True)
        assert np.isfinite(future).all()
        np.savez(FILE, s=s, q=q, w=w, projection=future, truth=truth)


if __name__ == "__main__":
    main()
