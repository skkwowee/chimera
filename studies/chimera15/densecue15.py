"""Check subsecond information in the final second of each development history."""

import numpy as np
import pandas as pd
from observed15 import OUT, extract, sources


def main():
    root = OUT.parent / "chimera12"
    d = pd.concat([pd.read_csv(root / s / "rows.csv") for s in (".", "extra")], ignore_index=True)
    h = np.concatenate(
        [np.load(root / s / "history.npy", mmap_mode="r")[:, -3:, :, [0, 1, 2, 5, 3, 4]] for s in (".", "extra")]
    )
    events = np.load(OUT / "observed_local.npy", mmap_mode="r")
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "dense_local"
    cache.mkdir(exist_ok=True)
    feat = np.full((len(d), 9, 10, 10), np.nan, np.float32)
    done = set()
    missing = np.zeros((len(d), 9, 10), bool)
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        filename = cache / (name.replace("/", "_") + ".npy")
        a = np.load(filename) if filename.exists() else extract(path, d.iloc[ix], 8, 9, ("yaw", "pitch"))
        np.testing.assert_array_equal(a[:, ::4][..., [0, 1, 2, 3, 8, 9]], h[ix])
        if not filename.exists():
            np.save(filename, a)
        gaps = ~np.isfinite(a).all(3)
        assert not gaps[:, ::4].any()
        missing[ix] = gaps
        for step in range(1, 9):
            bad = gaps[:, step]
            a[:, step][bad] = a[:, step - 1][bad]
        assert np.isfinite(a).all()
        a[..., 4:8] *= a[..., 3:4] > 0
        np.testing.assert_array_equal(a[:, ::4, :, 4:8], events[ix, -3:])
        feat[ix] = a
        done.add(name)
        print(len(done), len(ix), flush=True)
    assert done == set(names) and np.isfinite(feat).all()
    np.save(OUT / "dense_missing.npy", missing)
    print("missing player frames", missing.sum(), "affected windows", missing.any((1, 2)).sum())
    np.save(OUT / "dense_local.npy", feat)


if __name__ == "__main__":
    main()
