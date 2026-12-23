"""Separate the direct probability of any fight into state, demo actions and sight proxies."""

import numpy as np
from crocoiteeuclaseglintcount16 import SPLITS, data, fit, load, load_data, pooled, store


def main():
    b, _, _, _ = load()
    f = data()
    _, designs = load_data()
    s, flags = designs["flags"]
    base, active, sight = pooled(f, s, flags)
    onset = f["times"][:, 0] < 193
    # Three summaries of each channel in the same order as pooled().
    extra = sight[:, active.shape[1] :]
    assert extra.shape[1] == 48
    out = {}
    with np.load(store("count")) as old:
        for split in SPLITS:
            tr = b[split + "_tr"] & f["keep"]
            te = b[split + "_te"]
            for name, x in (
                ("state", base),
                ("actions", active),
                ("geometry", np.c_[active, extra[:, :18]]),
                ("motion", np.c_[active, extra[:, :27]]),
                ("sightOnly", np.c_[base, extra]),
            ):
                out[split + "_" + name] = (fit(x, onset, tr, s.shape[1]) * te).sum(0)
            out[split + "_all"] = old[split + "_hit"]
            print(split)
    np.savez(store("ablate"), **out)


if __name__ == "__main__":
    main()
