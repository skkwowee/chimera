"""As-of histories for two distinct clocks. No future tick enters these features."""

import numpy as np
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasevanesector16 import OUT, data, read
from fuseclock16 import rounds


def store(k):
    return OUT / ("crocoiteeuclasecant" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()

    anchor = read("anchor", flint)
    i = anchor["i"]
    ids = np.r_[np.arange(len(n["r"])), i]
    r = n["r"][ids]
    tick = np.r_[n["tick"], n["tick"][i] + anchor["dt"]]
    slots = np.array([32, 24, 16, 12, 8, 6, 4, 3, 2, 1, 0])
    x = np.zeros((len(ids), len(slots), 10, 8), "f")
    cues = np.zeros((len(ids), 32, 10, 3), bool)
    for rnd, start, _, state, events in rounds(d):
        pos = np.flatnonzero(r == rnd)
        if not len(pos):
            continue
        t = tick[pos] - start
        assert t.min() >= 32
        x[pos] = state[t[:, None] - slots]
        cues[pos] = events[t[:, None] - np.arange(31, -1, -1)][:, :, :, [4, 5, 6]]
    size = len(n["r"])
    np.testing.assert_array_equal(x[:size][:, [0, 2, 4, -1]], n["x"])
    np.testing.assert_array_equal(x[size:][:, [2, 4, -1]], anchor["x"])
    np.testing.assert_array_equal(cues[:size][:, :, :, [0, 2]], n["cue"])
    np.savez(store("history"), x=x[:size], cue=cues[:size], after=x[size:], reports=cues[size:], slots=slots)


if __name__ == "__main__":
    main()
