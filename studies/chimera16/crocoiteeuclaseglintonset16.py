"""Fix conditional actor ranking and change only the probability of any gun kill."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import losses, score, units
from crocoiteeuclasefoamtime16 import OUT, ember
from crocoiteeuclaseglintroll16 import SPLITS, V, foam, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ember("pair")) as f:
        y = f["y"].astype(float)
        keep = f["keep"]
    hit = y.sum(1)
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(store("ablate")) as net, np.load(foam("path")) as a:
        for split in SPLITS:
            initial = a[split + "_joint_first"]
            chance = initial.sum(1)
            which = initial / chance[:, None].clip(1e-15)
            vals = {}
            for name in ("foam", "state", "actions", "geometry", "motion", "sightOnly", "all"):
                p = chance if name == "foam" else net[split + "_" + name]
                delta = which * p[:, None] - y
                np.testing.assert_allclose(delta.sum(1)[keep], (p - hit)[keep], atol=1e-8)
                vals[name] = np.c_[
                    losses(hit, p),
                    (delta**2).sum(1) + (p - hit) ** 2,
                    ((delta @ np.eye(10)[V]) ** 2).sum(1) + (p - hit) ** 2,
                    p,
                    hit,
                ]
            for ref in ("foam", "actions", "all"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "onset",
                    vals,
                    ["any", "log", "first", "victim", "predicted", "observed"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseglintonset.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
