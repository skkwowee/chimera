"""Conditional on a unique turn to a common source, select which player reorients."""

import numpy as np
from crocoiteeuclaseaixlabel16 import data, read, store, weave
from crocoiteeuclasecalicofit16 import race
from crocoiteeuclaseoxfordpool16 import sat


def build(a, l):
    idx = np.flatnonzero(l["eligible"])
    key = a["i"][idx] * 10 + a["v"][idx]
    order = idx[np.argsort(key, kind="stable")]
    keys, h, cnt = np.unique(a["i"][order] * 10 + a["v"][order], return_inverse=True, return_counts=True)
    alt = np.arange(len(h)) + 1
    alt[cnt.cumsum() - 1] = cnt.cumsum() - cnt
    return order, keys // 10, h, cnt, alt


def main():
    b, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read("field", store)
    ext = read("axis", store)
    q = read("field", sat)
    order, reads, h, count, alt = build(a, l)
    base = z["base"][order]
    state = np.c_[base, z["vision"][order]]
    move = z["move"][order]
    ctx = z["context"][order]
    turn = ext["move"][order]
    cue = np.c_[z["gun"][order], z["foot"][order]]
    core = np.c_[state, move, ctx]
    out = {}
    inputs = dict(
        base=base,
        state=state,
        motion=np.c_[state, move],
        rotate=np.c_[state, move[alt]],
        context=core,
        wrong=np.c_[state, move, ctx[alt]],
        cue=np.c_[core, cue],
        axis=np.c_[core, turn],
        old=np.c_[core, turn[alt]],
        short=np.c_[base, move[:, :5]],
        compact=np.c_[base[:, :4], move[:, :5], q["wall"][order, -1]],
    )
    for tag, x in inputs.items():
        for mode, limit in [("fast", 28), ("late", 60)]:
            y = l["delay"][order] <= limit
            eligible = (np.bincount(h, y) == 1) & (count > 1)
            for k, p in race(b, a, x, h, reads, eligible, y, False):
                out[k + mode + tag] = p.astype("f")
        print(tag, flush=True)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
