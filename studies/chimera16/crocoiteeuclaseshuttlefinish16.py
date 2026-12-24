"""Recover event-confirmed defuse completers as targets only."""

import numpy as np
from crocoiteeuclaseshuttlelaw16 import data, heddle, read, store, weave
from fuseclock16 import rounds


def main():
    b, d, *_ = data()
    h = read("data", weave)
    g = read("grid", heddle)
    s = read("access", store)
    r = h["r"]
    fin = np.full(len(d), -1)
    end = np.full(len(d), -1)
    for row, _start, _bomb, _x, e in rounds(d):
        t, j = np.where(e[:, :, 2] > 0)
        if not len(j):
            continue
        assert len(j) == 1 and j[0] >= 5
        fin[row] = j[0]
        end[row] = t[0]
    print(
        "misses",
        np.unique(r[(fin[r] < 0) & (h["win"] == 0)]).size,
        np.unique(r[(fin[r] >= 0) & (h["win"] == 1)]).size,
        flush=True,
    )
    np.testing.assert_array_equal(fin[r] >= 0, h["win"] == 0)
    won = fin[r] >= 0
    assert g["live"][np.arange(len(r))[won], fin[r][won]].all()
    assert (end[r[won]] > g["age"][won]).all()
    print("won,switched", len(np.unique(r[won])), len(np.unique(r[won & (s["who"] != fin[r])])))
    np.savez(store("finish"), fin=fin[r], end=end[r])


if __name__ == "__main__":
    main()
