"""Conditional target discrimination across realized lead and cue subsets."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import load, score, units
from crocoiteeuclasemeritfactor16 import OUT, SPLITS, store


def main():
    b, z, d, _ = load()
    with np.load(store("quiet")) as f:
        v = dict(f)
    row = v["q"][v["i"]]
    ids, r = np.unique(z["r"][b["s"][row]], return_inverse=True)
    y = v["order"]
    pick = (y.sum(1) == 1) & (v["mask"].sum(1) > 1) & v["rot"]
    t = v["time"]
    act = v["enemy"][:, :, 4:12]
    step = ((act[:, :, 0] > 0) & v["mask"]).any(1)
    fire = ((act[:, :, 1] > 0) & v["mask"]).any(1)
    scopes = dict(
        multi=pick,
        fast=pick & (t <= 16),
        mid=pick & (t > 16) & (t <= 32),
        late=pick & (t > 32),
        walk=pick & step,
        fire=pick & fire,
        fresh=pick & (v["age"] <= 8),
        old=pick & (v["age"] > 32),
    )
    given = units(dict(r=ids), r, scopes)
    print({k: int(x.sum()) for k, x in scopes.items()})
    rows = []
    with np.load(store("net")) as net, np.load(store("orient")) as extra:
        for split in SPLITS:
            vals = {}
            for name in ("range", "aim", "wrong", "lag", "history", "early", "recent", "both", "misplaced"):
                if name in ("range", "aim", "wrong", "lag"):
                    p = net[split + "_" + name + "_target"]
                else:
                    p = extra[split + "_" + ("wrong" if name == "misplaced" else name)]
                vals[name] = np.c_[((p - y) ** 2).sum(1), ~y[np.arange(len(y)), p.argmax(1)]]
            score(rows, d, given, split, "time", vals, ["brier", "error"], "aim")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemerittiming.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
