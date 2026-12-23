"""Predict individual gun-casualty hazards conditional on reaching each interval."""

import itertools

import numpy as np
from crocoiteeuclasedriftlogit16 import solve
from crocoiteeuclasedriftscore16 import OUT
from crocoiteeuclasedriftslot16 import SPLITS, ledger, load, markers
from crocoiteeuclasedriftslot16 import store as drift

TIMES = (96, 192, 320)


def store(key):
    return OUT / ("crocoiteeuclaseember" + key + "-local.npz")


def train(b, row, x, nstate, lag, out, key):
    edges = (0, 32, 96, 192)
    tr = {s + t: b[s + t][:, row] for s in SPLITS for t in ("_tr", "_te")}
    for split in SPLITS:
        surv = np.ones(len(row))
        probs = []
        for start, end in itertools.pairwise(edges):
            tr["win"] = (lag <= end).astype(float)
            p = solve(tr, split, x, lag > start, nstate)
            surv *= 1 - p
            probs.append(1 - surv)
        out[str(split) + "_" + key] = np.column_stack(probs)


def main():
    b, z, _, _ = load()
    count = ledger(b, z)
    with np.load(drift("clock")) as f:
        c = dict(f)
    out = {}
    with np.load(drift("slot")) as ref:
        for delay in TIMES:
            k = str(delay) + "_"
            i, j, x, options = markers(b, z, c, delay, count)
            np.testing.assert_array_equal(i, ref[k + "row"])
            np.testing.assert_array_equal(j, ref[k + "slot"])
            lag = c["lag"][i, j] - delay
            assert (lag > 0).all()
            for tag in ("response", "all", "wrong") if delay == 192 else ("response",):
                train(b, i, np.c_[x, options[tag]], x.shape[1], lag, out, k + tag)
                print(delay, tag)
    np.savez(store("hazard"), **out)


if __name__ == "__main__":
    main()
