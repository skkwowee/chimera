"""Evaluate shared weights on unseen first and second duel combinations."""

import numpy as np
from crocoiteeuclasebowlaw16 import SPLITS, arc, curves, exact, load, path, prior, timeline, zen
from crocoiteeuclasecordsource16 import SHARE, features, store


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        pair = dict(f)
    with np.load(arc("data")) as f:
        data = dict(f)
    out = {}
    with np.load(store("source")) as f:
        weights = dict(f)
    with np.load(prior("net")) as net, np.load(zen("precision")) as bank, np.load(arc("gap")) as gap:
        for split in SPLITS:
            combined = {**dict(bank), split + "_forward_64": gap[split + "_context_64"]}
            stages = dict(curves(timeline(net, split, a), combined, split))["forward"]
            for key in SHARE:
                joint, second = exact(b, pair, split, features(pair, data, key), weights[split + "_" + key], stages)
                out[split + "_" + key] = joint
                out[split + "_" + key + "_second"] = second
            print(split)
    np.savez(store("follow"), **out)


if __name__ == "__main__":
    main()
