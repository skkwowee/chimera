"""Reconstruct the locked undirected teammate distance matrix at development cuts."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from history16 import OUT, development

source = Path(__file__).resolve().parents[1] / "chimera13"
sys.path.insert(0, str(source))
from geometry import graph


def main():
    d, h, r, _ = development()
    ref = json.loads((source / "geometry.json").read_text())
    out = np.full((len(d), 5, 5), np.nan, dtype=np.float32)
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref[name]["sha256"]
        tree, paths = graph(path)
        xyz = h[ix, -1, 5:, :3]
        error, node = tree.query(xyz)
        route = paths[node[:, :, None], node[:, None, :]]
        direct = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
        trust = np.isfinite(route) & (error[:, :, None] < 180) & (error[:, None, :] < 180)
        out[ix] = np.where(trust, np.maximum(route, direct), direct)
        print(name, flush=True)
    live = h[:, -1, 5:, 5] > 0
    mask = live[:, None, :] & ~np.eye(5, dtype=bool)
    near = np.where(mask, out / 1500, 5).min(2).clip(max=3)
    avg = (mask * out / 1500).sum(2) / mask.sum(2).clip(min=1)
    np.testing.assert_allclose(np.stack([near, avg], -1) * live[..., None], r[:, -1, 5:, :2], atol=1e-6)
    assert np.isfinite(out).all()
    np.save(OUT / "ctpaths-local.npy", out)


if __name__ == "__main__":
    main()
