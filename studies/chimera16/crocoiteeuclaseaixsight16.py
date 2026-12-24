"""Development labels only. Geometry between a potential trader and the opening shooter."""

import numpy as np
from crocoiteeuclaseaixlabel16 import data, read, store, weave
from fuseclock16 import rounds
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def candidates(a):
    i, u, v = a["i"], a["u"], a["v"]
    return np.flatnonzero((a["actor"][i] == v) & (a["victim"][i] != u))


def main():
    _, d, *_ = data()
    a = read("data", weave)
    idx = candidates(a)
    i, u, v = [a[k][idx] for k in ("i", "u", "v")]
    r = a["r"][i]
    offsets = np.arange(0, 65, 4)
    f = np.zeros((len(i), len(offsets) + 1, 2, 8), "f")
    for rid, start, _, frames, _ in rounds(d):
        h = np.flatnonzero(r == rid)
        t = a["tick"][i[h]] - start
        times = np.c_[t, t[:, None] + a["dt"][i[h], None] + offsets]
        assert (times >= 0).all()
        row, col = np.where(times < len(frames))
        j = h[row]
        for side, slot in enumerate((u, v)):
            f[j, col, side] = frames[times[row, col], slot[j], :8]
    alive = (f[:, :, :, 0] > 0).all(2)
    assert alive[:, 0].all()
    eye = f[:, :, :, 2:5].copy()
    eye[:, :, :, 2] += 64 - 18 * f[:, :, :, 7]
    body = eye[:, :, 1].copy()
    body[:, :, 2] -= 19 - 4 * f[:, :, 1, 7]
    visible = np.zeros_like(alive)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        j, t = np.where(alive[ix])
        j = ix[j]
        origin = eye[j, t, 0]
        visible[j, t] = clear(scene, origin, eye[j, t, 1]) | clear(scene, origin, body[j, t])
        del scene, mesh, tri
    np.testing.assert_array_equal(visible[:, 0], a["wall0"][i, u, v])
    print(len(i), visible[:, 1:].any(1).sum())
    np.savez(store("sight"), idx=idx, visible=visible)


if __name__ == "__main__":
    main()
