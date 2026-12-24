"""Competing recorded round end or first defuse attempt before the next eligible death."""

import numpy as np
from crocoiteeuclasefilamentfit16 import OUT, labels, read, store, weave


def main():
    h = read("data", weave)
    yes, t, a, v = labels(h)
    r = h["r"]
    n = int(h["size"])
    with np.load(OUT / "fuseclock-local.npz") as z:
        ids = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][ids], r)
        age = h["tick"] - z["tick"][ids]
        left = z["end"][ids] - age
        tap = np.where(z["wait"][ids] < 0, 9999, z["wait"][ids] - age)
    assert min(tap) > 0 and min(left) >= 0
    print("after end", sum(yes & (h["dt"] > left)))
    end = left < 512
    first = (tap <= 512) & (tap < h["dt"])
    state = np.where(yes, 2 - t.astype(int), 0)
    gap = (~yes) & end
    out = dict(
        left=left,
        tap=tap,
        age=age,
        plain=state,
        terminal=np.where(gap, 3, state),
        clock=np.where(end, 3, 0),
        touch=np.where(first, 3, state),
        both=np.where(first, 3, np.where(gap, 4, state)),
        attempt=np.where(first, 3, 0),
    )
    for name, s in out.items():
        print(name, np.bincount(s[:n]) if s.max() < 10 else s.min())
    np.savez(store("end"), **out)


if __name__ == "__main__":
    main()
