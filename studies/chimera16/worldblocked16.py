"""Potential sight openings for mutually blocked quiet pairs. Development only."""

from pathlib import Path

import numpy as np
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from worldnewhit16 import main as run


def project(meta, t, old, now, u, s, v, rev, quiet, peer, aim, base, study=None):
    assert np.array_equal(quiet, quiet[rev])
    bank = clouds(meta.assign(seconds=t["clock"] + 0.25))
    eye = now[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    body = now[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * now[:, :, 11]
    move = now[:, :, :3] - old[:, :, :3]
    move[:, :, 2] = 0
    move *= np.minimum(1, 65 / np.linalg.norm(move, axis=2, keepdims=True).clip(1))
    alt = move[np.arange(len(meta))[:, None], peer]
    motion = {"full": move, "reverse": -move, "swap": alt}
    if study is not None:
        motion = {"full": move, "shooter": move, "target": move, "still": np.zeros_like(move)}
    views = {name: np.zeros((len(u), 3), bool) for name in motion}
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / f"tris/de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        pick = np.flatnonzero((quiet if study is None else True) & np.isin(u, ids))
        row = u[pick]
        a, b = s[pick], v[pick]
        for key, z in motion.items():
            offset = np.zeros_like(eye)
            for k, scale in enumerate([1, 2, 4]):
                start = eye[ids].reshape(-1, 3)
                step = z[ids] * scale
                ok = clear(scene, start, start + step.reshape(-1, 3)).reshape(len(ids), 10)
                offset[ids] = np.where(ok[:, :, None], step, offset[ids])
                src = eye[row, a] if key == "target" else eye[row, a] + offset[row, a]
                shift = 0 if key == "shooter" else offset[row, b]
                dst = body[row, b] + shift
                line = clear(scene, src, dst) | clear(scene, src, eye[row, b] + shift)
                views[key][pick, k] = line & ~obscured(bank, row, src, dst)
        del mesh, scene, tri

    def add(z):
        return np.c_[base, z, z * aim[:, None], z[rev], z[rev] * aim[rev, None]]

    f = views["full"]
    if study is not None:
        assert not views["still"][quiet].any()
        return study(views, add(f), u, s, v, rev, peer, aim, now)
    designs = {
        "frozen": base,
        "full": add(f),
        "reverse": add(views["reverse"]),
        "swap": add(views["swap"]),
        "short": add(f[:, :1]),
        "long": add(f[:, 2:]),
    }
    tests = [("full", key) for key in designs if key != "full"] + [("short", "frozen"), ("long", "frozen")]
    return designs, tests


if __name__ == "__main__":
    run(project, "worldblocked16")
