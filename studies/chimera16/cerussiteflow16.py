"""Cerussite. Associate the first damage and fatal edges with a clock.

First action is any gun shot, opposing HP damage or death. Bin 1..31,
32..63, 64..127, 128..320, or no action. Find the first positive
opposing gun HP edge and the first opposing gun death. If both edges
are unique, distinguish the same pairing, the reverse and all other
outcomes. Simultaneous first damage pairs go to the no-unique-hit
branch. Maintain every preplant pause. Development only.
"""

import numpy as np
from lazulitescore16 import OUT, setup

FILE = OUT / "cerussiteflow-labels-local.npz"
BINS = (31, 63, 127, 320)


def build():
    z, b, u, _, _ = setup()
    r = z["r"][u]
    t = z["tick"][u]
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    n = len(u)
    first = np.full(n, 999)
    pair = np.full(n, 50)
    tie = np.zeros(n, bool)
    for i, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tt, s, v, gun, kind, hp = raw[l:h].T
        dt = tt - t[i]
        ok = (dt > 0) & (dt <= 320) & (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        if not ok.any():
            continue
        first[i] = dt[ok].min()
        ok &= dt == first[i]
        edges = np.unique(s[ok] * 5 + v[ok] % 5)
        if len(edges) == 1:
            pair[i] = edges[0]
        else:
            tie[i] = True
    slot = np.arange(50)
    reverse = (1 - slot // 25) * 25 + (slot % 5) * 5 + (slot % 25) // 5
    hit = pair[:, None] == slot
    killed = b["y"][..., 0]
    same = hit & killed
    turn = hit & killed[:, reverse]
    rest = killed & ~hit & ~hit[:, reverse]
    assert not (hit & ~b["possible"]).any()
    np.testing.assert_array_equal((same | turn[:, reverse] | rest), killed)
    index = np.searchsorted(BINS, b["action"])
    assert not (killed.any(1) & (index == 4)).any()
    assert not (hit.any(1) & (first < b["action"])).any()
    print("ties", tie.sum(), "bin/action,hit,same,turn,other,keep")
    for j in range(5):
        k = index == j
        print(j, k.sum(), *[a[k].sum() for a in (hit, same, turn, rest, b["y"][..., 3])])
    return dict(u=u, bucket=index, first=first, hit=hit, same=same, turn=turn, rest=rest, tie=tie, reverse=reverse)


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
