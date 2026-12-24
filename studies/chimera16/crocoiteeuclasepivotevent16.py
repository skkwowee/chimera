"""Postplant gun contact and resolved trade labels up to first live defuse."""

import numpy as np
from crocoiteeuclaseorbitgear16 import OUT, north


def store(k):
    return OUT / ("crocoiteeuclasepivot" + k + "-local.npz")


def labels(n):
    with np.load(OUT / "fuseclock-local.npz") as f:
        stops = dict(zip(f["r"], f["wait"], strict=True))
    with np.load(OUT / "fusecover-events-local.npz") as a:
        e = a["events"]
    e = e[(e[:, 1] > 0) & (e[:, 2] >= 0) & (e[:, 3] >= 0) & (e[:, 2] // 5 != e[:, 3] // 5) & (e[:, 4] == 1)]
    out = {
        k: np.full(len(n["r"]), -1, int)
        for k in ("hurt", "kill", "hurtTick", "killTick", "return", "tradeTick", "state")
    }
    valid = n["plant"] <= 768
    out["state"][valid] = 0
    for r in np.unique(n["r"][valid]):
        idx = (n["r"] == r) & valid
        rows = e[e[:, 0] == r]
        if stops[r] >= 0:
            rows = rows[rows[:, 1] < stops[r]]
        for death, key in enumerate(("hurt", "kill")):
            subset = rows[rows[:, 5] == death]
            if not len(subset):
                continue
            tick = subset[:, 1].min()
            pairs = np.unique(subset[subset[:, 1] == tick, 2:4], axis=0)
            out[key + "Tick"][idx] = tick
            if len(pairs) > 1:
                out[key][idx] = -2
                if death:
                    out["state"][idx] = 5
                continue
            a, b = pairs[0]
            assert n["live"][idx][:, [a, b]].all()
            # indices 0..24 T deals damage, 25..49 CT deals damage.
            out[key][idx] = min(a, b) * 5 + max(a, b) - 5 + 25 * (a >= 5)
            if death:
                reply = subset[
                    (subset[:, 1] > tick) & (subset[:, 1] <= tick + 128) & (subset[:, 3] == a) & (subset[:, 2] != b)
                ]
                out["state"][idx] = 1 + 2 * (a >= 5) + int(len(reply) > 0)
                if len(reply):
                    first = reply[reply[:, 1].argmin()]
                    out["return"][idx] = first[2]
                    out["tradeTick"][idx] = first[1]
                    assert n["live"][idx, first[2]].all()
    return out


def main():
    with np.load(north("nav")) as a:
        n = dict(a)
    out = labels(n)
    for key in ("hurt", "kill"):
        print(key, [(int(m.sum()), len(np.unique(n["r"][m]))) for m in (out[key] >= 0, out[key] == -2)])
    print(np.bincount(out["state"] + 1))
    np.savez(store("event"), **out)


if __name__ == "__main__":
    main()
