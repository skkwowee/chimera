"""Forecast each firing lane at the quarter-second update. Development only."""

from functools import partial

import numpy as np
from gapcorner16 import paths
from worldrevrole16 import main, prepare, study


def build(d, now, past, age, live, k, u, i, j, full, *, updated, extension=None):
    def select(d, past, age, live, k, roles, shots, base, angles, features, flags):
        z = np.c_[features(angles), flags]
        e, a, b, data = paths(d, updated, now)
        np.testing.assert_array_equal([e, a, b], [u, i, j])
        # Static lateral probes and projected wall clearance at .25, .5 and 1 s.
        corner = np.c_[z, data[:, 3:, :, 2].reshape(len(u), -1)]
        opts = dict(base=z, corner=corner)
        for h, name in enumerate(["lane", "reverse", "peer"]):
            opts[name] = np.c_[corner, data[:, h, :, 2]]
        for h, name in enumerate(["shooter", "target"]):
            opts[name] = np.c_[corner, data[:, 0, :, h]]
        opts["joint"] = np.c_[corner, data[:, 0].reshape(len(u), -1)]
        if extension is not None:
            return partial(extension, opts["lane"])
        pairs = [
            ("corner", "base"),
            ("lane", "base"),
            ("lane", "corner"),
            ("lane", "reverse"),
            ("lane", "peer"),
            ("lane", "shooter"),
            ("lane", "target"),
            ("joint", "lane"),
            ("joint", "base"),
        ]
        return partial(study, opts, comparisons=pairs, detail=True)

    return prepare(d, now, past, age, live, k, u, i, j, full, updated=updated, selector=select)


if __name__ == "__main__":
    main(prepare=build, quarter=True, prefix="worldrevaccess16")
