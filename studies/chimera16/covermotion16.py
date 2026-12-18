"""Cross historical endpoint positions to isolate which movement changed torso exposure."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")
    z = np.zeros((len(d), 10, 10, 2, 2), bool)
    side = np.arange(10) // 5
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        x = h[ix, -2:]
        live = x[:, -1, :, 5] > 0
        r, a, b = np.where(live[:, :, None] & live[:, None, :] & (side[:, None] != side))
        for i in (0, 1):
            for j in (0, 1):
                eye = x[r, i, a, :3].copy()
                eye[:, 2] += 64 - 18 * x[r, i, a, 11]
                body = x[r, j, b, :3].copy()
                body[:, 2] += 45 - 14 * x[r, j, b, 11]
                v = clear(scene, eye, body)
                if i == j:
                    np.testing.assert_array_equal(v, rays[ix[r], i, a, b, 0])
                z[ix[r], a, b, i, j] = v
        del mesh, scene, tri
    np.save(OUT / "covermotion-local.npy", z)
    before = z[:n, :, :, 0, 0]
    lost = before & ~z[:n, :, :, 1, 1]
    by_target = ~z[:n, :, :, 0, 1]
    by_source = ~z[:n, :, :, 1, 0]
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -2:]
    when = np.load(OUT / "outcomes-local.npz")["when"][:n]
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    help_count = (seen & (side[:, None] != side)).sum(1)[:, :, None] - seen.transpose(0, 2, 1)
    rows = []
    for key, mask in (
        ("all", lost),
        ("prior_hit", lost & contact[:, 0].astype(bool)),
        ("recent_hit", lost & contact.any(1)),
    ):
        for who, sel in (
            ("target", by_target & ~by_source),
            ("source", by_source & ~by_target),
            ("both", by_source & by_target),
            ("joint", ~by_target & ~by_source),
        ):
            r, a, b = np.where(mask & sel)
            win = dev.win.to_numpy()[r] == (b < 5)
            rows.append(
                dict(
                    group=key,
                    motion=who,
                    pairs=len(r),
                    windows=len(np.unique(r)),
                    covered=(help_count[r, a, b] > 0).sum(),
                    survived=(when[r, b] == 0).sum(),
                    wins=win.sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "covermotion.csv", index=False)


if __name__ == "__main__":
    main()
