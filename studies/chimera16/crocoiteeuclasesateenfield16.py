"""Compute wall occlusion and as-of gaze changes relative to a frozen mid-history opponent."""

import numpy as np
from crocoiteeuclaseheddlefield16 import unit
from crocoiteeuclaserelaypair16 import axis, project
from crocoiteeuclasesateenstage16 import data, pop, read, store, weave
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def main():
    _, d, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    i, u, v = a["i"], a["u"], a["v"]
    x = a["x"].astype("f")
    live = np.zeros((len(x), 10), bool)
    live[i, v] = True
    eye = x[:, :, :, 2:5].copy()
    eye[:, :, :, 2] += 64 - 18 * x[:, :, :, 7]
    body = eye.copy()
    body[:, :, :, 2] -= 19 - 4 * x[:, :, :, 7]
    wall = np.zeros((len(i), 4), bool)
    for name, ix in d.iloc[a["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for t in range(4):
            origin = eye[i[ix], t, u[ix]]
            wall[ix, t] = clear(scene, origin, eye[i[ix], t, v[ix]]) | clear(scene, origin, body[i[ix], t, v[ix]])
        del scene, mesh, tri
    np.testing.assert_array_equal(wall[:, 3], a["wall0"][i, u, v])
    np.testing.assert_array_equal(wall[:, 0], a["wall32"][i, u, v])
    gaze = np.stack([axis(x[:, t])[i, u] for t in range(4)], axis=1)
    frozen = unit(body[i, 1, v] - eye[i, 1, u])
    err = project(gaze, frozen[:, None])
    pre = (err[:, 0] - err[:, 1]) / 2
    post = err[:, 2] - err[:, 3]
    delta = (post - pre).clip(-30, 30) / 30
    dist = np.linalg.norm(body[i, 1, v] - eye[i, 1, u], axis=1)
    bank = np.full(live.shape + (10,), -1)
    bank[i, u, v] = np.arange(len(i))
    rivals = 5 * (v[:, None] // 5) + np.arange(5)
    alt = bank[i[:, None], u[:, None], rivals]
    offset = np.abs(dist[:, None] - dist[alt])
    offset[(alt < 0) | (rivals == v[:, None])] = np.inf
    other = np.where(np.isfinite(offset.min(1)), alt[np.arange(len(i)), offset.argmin(1)], np.arange(len(i)))
    assert (i[other] == i).all() and (u[other] == u).all()
    aim = []
    for t in range(4):
        origin = eye[i, t, u]
        for target in (eye, body):
            gap = target[i, t, v] - origin
            angle = project(gaze[:, t], unit(gap))
            lateral = np.linalg.norm(gap, axis=1) * np.sin(np.deg2rad(angle.clip(0, 90)))
            aim.append(np.exp(-lateral / 10))
    align = np.stack(aim, 1).reshape(len(i), 4, 2)
    speed = np.linalg.norm(np.diff(eye[i, :, u, :2], axis=1), axis=2) / np.array([64, 32, 32])
    signals = a["cues"][i, :, v]
    burst = signals[:, 15:20].any(1)
    prior = signals[:, :15].any(1)
    fresh = burst & ~prior
    print("walls", wall.sum(0), "fresh", fresh.sum(0), "eligible", (other != np.arange(len(i))).sum())
    np.savez(
        store("field"),
        wall=wall,
        delta=delta,
        other=other,
        pre=pre,
        post=post,
        dist=dist,
        align=align,
        speed=speed,
        burst=burst,
        fresh=fresh,
        prior=prior,
        recent=signals[:, 27:].any(1),
        full=signals.any(1),
        visibility=f["clear"],
    )


if __name__ == "__main__":
    main()
