"""Competing next states: plant, either side wins before a plant, or continued live round."""

import numpy as np
from crocoiteeuclasenorthclock16 import SPLITS, contexts, panel, regress, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    y = b["win"][q]
    ended = z["remaining"][b["s"][q]] - 224 <= 768
    outcome = np.where(plant <= 768, 0, np.where(ended, 1 + y.astype(int), 3))
    print(np.bincount(outcome[keep]))
    out = dict(outcome=outcome)
    with np.load(store("clock")) as net:
        for tag, x in contexts(base):
            if tag not in ("clock", "carry", "guard"):
                continue
            for split in SPLITS:
                tr = b[split + "_tr"][:, q] & keep
                te = b[split + "_te"][:, q].argmax(0)
                k = split + "_" + tag
                p = net[k][:, 1]
                ends = np.stack([regress(tr & (outcome != 0), te, x, outcome == j) for j in (1, 2, 3)], 1)
                prob = np.c_[p, (1 - p[:, None]) * ends / ends.sum(1, keepdims=True)]
                # Never supply actual future states to a test-row forecast.
                value = np.stack([regress(tr & (outcome == j), te, base, y) for j in (0, 3)], 1)
                out[k] = np.c_[prob, value]
            print(tag)
    np.savez(store("end"), **out)


if __name__ == "__main__":
    main()
