"""Reference static sight segments via the local Awpy triangle checker on development rows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from awpy.visibility import VisibilityChecker


def main():
    root = Path("outputs/chimera12")
    maps = pd.read_csv(root / "rows.csv")["map"].to_numpy()
    h = np.load(root / "history.npy", mmap_mode="r")
    assert len(maps) == len(h)
    # Channel 11 is duck_amount in chimera12/build.py FIELDS.
    assert h[:, -2:, :, 11].min() >= 0 and h[:, -2:, :, 11].max() <= 1
    folder = Path.home() / ".awpy/tris"
    sample = []
    for name in sys.argv[1:] or ["mirage", "nuke", "vertigo"]:
        rows = np.flatnonzero(maps == name)
        assert rows.size
        print("Building", name, flush=True)
        checker = VisibilityChecker(path=folder / f"de_{name}.tri")
        rng = np.random.default_rng(1616)
        start = len(sample)
        for t in (-1, -2):
            x = h[rows, t]
            live = x[..., 5] > 0
            ids = np.arange(10) // 5
            k, i, j = np.where(live[:, :, None] & live[:, None, :] & (ids[:, None] != ids))
            dist = np.linalg.norm(x[k, i, :3] - x[k, j, :3], axis=1)
            near = np.argpartition(dist, len(k) // 10)[: len(k) // 10]
            picked = rng.choice(near, 100, replace=False)
            rest = rng.choice(np.setdiff1d(np.arange(len(k)), picked), 100, replace=False)
            for a in np.r_[picked, rest]:
                viewer = x[k[a], i[a]]
                target = x[k[a], j[a]]
                eye = viewer[:3].astype(float)
                torso = target[:3].astype(float)
                eye[2] += 64 - 18 * float(viewer[11])
                torso[2] += 45 - 14 * float(target[11])
                visible = checker.is_visible(eye.tolist(), torso.tolist())
                sample.append((rows[k[a]], t, i[a], j[a], visible))
        del checker
        frame = pd.DataFrame(sample, columns=["r", "t", "i", "j", "visible"])
        assert not frame.duplicated(["r", "t", "i", "j"]).any()
        print(name, len(frame) - start, frame.visible.iloc[start:].sum(), flush=True)
        np.savez("outputs/chimera16/rayref-local.npz", **{k: frame[k].to_numpy() for k in frame})


if __name__ == "__main__":
    main()
