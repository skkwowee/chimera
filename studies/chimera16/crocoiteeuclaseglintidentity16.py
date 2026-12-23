"""Separate when a fight happens from who wins it given an event occurs."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import score, units
from crocoiteeuclasefoamtime16 import OUT, ember
from crocoiteeuclaseglintroll16 import SPLITS, G, V, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(ember("pair")) as f, np.load(ember("roll")) as old, np.load(store("align")) as a:
        for event, label in (("first", "y"), ("second", "follow")):
            y = f[label].astype(float)
            keep = f["keep"] & y.any(1)
            groups = units(dict(r=ids), r, dict(given=keep))
            for split in SPLITS:
                vals = {}
                for name in ("wrong", "action", "response", "same", "half", "full"):
                    bank = old if name in ("wrong", "action", "response") else a
                    q = bank[split + "_" + name + "_" + event]
                    conditional = q / q.sum(1, keepdims=True).clip(1e-15)
                    np.testing.assert_allclose(conditional[keep].sum(1), 1)
                    if name == "same":
                        ref = conditional
                    if event == "first" and name in ("half", "full"):
                        np.testing.assert_allclose(conditional[keep], ref[keep], atol=1e-9)
                    delta = conditional - y
                    vals[name] = np.c_[
                        (delta**2).sum(1),
                        ((delta @ np.eye(10)[V]) ** 2).sum(1),
                        ((delta @ np.eye(10)[G]) ** 2).sum(1),
                        delta[:, G < 5].sum(1) ** 2,
                    ]
                for key in ("same", "action"):
                    score(rows, d, groups, split, event, vals, ["pair", "victim", "shooter", "side"], key)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseglintidentity.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
