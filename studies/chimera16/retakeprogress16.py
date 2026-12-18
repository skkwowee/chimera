"""Directed approach over two seconds, frozen bomb after plant only."""

import hashlib
import json
from pathlib import Path

import numpy as np
from approachray16 import sample
from history16 import DEST, OUT, development
from pairpaths16 import graph


def main():
    d, h, _, _ = development()
    route = np.load(OUT / "approachray-local.npz")
    ix = route["ix"]
    np.testing.assert_array_equal(ix, np.flatnonzero(h[:, -1, 0, 13] > 0))
    clock = np.load(DEST / "clock_local.npy")[ix]
    live = h[ix, -1, 5:, 5] > 0
    length = np.zeros((len(ix), 3, 5), dtype="f")
    ok = np.zeros_like(length, dtype=bool)
    hashes = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    for name, idx in d.iloc[ix].reset_index(drop=True).groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]["sha256"]
        tree, adj = graph(path)
        r, c = np.where(live[idx])
        r = idx[r]
        for j, lag in enumerate((2, 1, 0)):
            use = np.where(clock[r, 0] >= lag, -1 - 2 * lag, -1)
            _, length[r, j, c], ok[r, j, c] = sample(tree, adj, h[ix[r], use, 5 + c, :3], clock[r, 1:])
    np.testing.assert_allclose(length[:, -1], route["length"], atol=0.01)
    np.testing.assert_array_equal(ok[:, -1], route["trusted"])
    np.savez(OUT / "retakeprogress-local.npz", ix=ix, length=length, trusted=ok)


if __name__ == "__main__":
    main()
