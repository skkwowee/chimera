"""Static torso exposure after a short extrapolation in either horizontal direction."""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from sight16 import TriangleMesh, clear, rtcore_scene


def project(d, h, separate=False, scales=(0.5, 1.0)):
    assert len(scales) == 2
    assert len(d) == len(h)
    result = np.zeros((len(d), 10, 10, 2, 2), bool)
    parts = np.zeros(result.shape + (2,), bool) if separate else None
    side = np.arange(10) // 5
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        x = h[ix, -1]
        live = x[:, :, 5] > 0
        r, a, b = np.where(live[:, :, None] & live[:, None, :] & (side[:, None] != side))
        eye = x[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * x[:, :, 11]
        body = x[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * x[:, :, 11]
        step = x[:, :, :3] - h[ix, -2, :, :3]
        step[:, :, 2] = 0
        length = np.linalg.norm(step, axis=2)
        step *= np.minimum(1, 125 / length.clip(min=1))[:, :, None]
        for direction, sign in enumerate((1, -1)):
            for j, scale in enumerate(scales):
                shift = sign * scale * step
                # Freeze both points of a player if either path would cross static geometry.
                use = live & (length > 0)
                for point in (eye, body):
                    ok = clear(scene, point[use], (point + shift)[use])
                    use[use] = ok
                shift *= use[:, :, None]
                result[ix[r], a, b, direction, j] = clear(scene, (eye + shift)[r, a], (body + shift)[r, b])
                if separate:
                    # Project only the firing eye or only the opposing torso.
                    parts[ix[r], a, b, direction, j, 0] = clear(scene, (eye + shift)[r, a], body[r, b])
                    parts[ix[r], a, b, direction, j, 1] = clear(scene, eye[r, a], (body + shift)[r, b])
        del mesh, scene, tri
    return (result, parts) if separate else result


if __name__ == "__main__":
    d, h, _, _ = development()
    rays = project(d, h)
    print(rays.sum((0, 1, 2)))
    np.save(OUT / "projectray-local.npy", rays)
