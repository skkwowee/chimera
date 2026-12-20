"""Changes in rays to actual past torso positions using fixed current map samples and bearings."""

from pathlib import Path

import numpy as np
from forkangle16 import Angles
from history16 import OUT, development
from mapopen16 import probe
from pairpaths16 import graph


def main():
    d, h, _, _ = development()
    r, j = np.where(h[:, -1, :, 5] > 0)
    result = np.full((len(r), 16), -1, np.int16)
    for name, ix in d.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        geo = Angles(name, tree)
        ids = np.flatnonzero(np.isin(r, ix))
        for start in range(0, len(ids), 4096):
            b = ids[start : start + 4096]
            x = h[r[b], -1, j[b]]
            result[b] = probe(geo.scene, tree, x, np.zeros_like(x[:, :3]), [h[r[b], f, j[b]] for f in (-2, -3)])
        print(name, len(ids), flush=True)
        del geo
    assert (result >= 0).all() and result.max() <= 64
    old = np.load(OUT / "mapopen-local.npz")
    for key, x in dict(r=r, j=j, x=result[:, :4]).items():
        np.testing.assert_array_equal(old[key][:, :4] if key == "x" else old[key], x)
    np.savez(OUT / "mappast-local.npz", r=r, j=j, x=result)
    print(len(r), result.mean(0))


if __name__ == "__main__":
    main()
