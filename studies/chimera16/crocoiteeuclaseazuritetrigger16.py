"""Conditional diagnostics for previously closed lines. No future position as input."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuriteproject16 import FILE, RAY
from crocoiteeuclaseazuritescore16 import DATA, OUT, SPLITS, labels, load, score, units
from crocoiteeuclasespheneangle16 import links


def main():
    b, z, d0, _ = load()
    y, _, t, _, tie = labels(b, z)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(DATA) as f:
        d = dict(f)
    obs = d["obs"]
    a, l = d["a"][obs], d["l"][obs]
    i, j, h, rr, ss = links()
    possible = d["mask"][obs] & ~d["before"][obs]
    good = d["ok"]
    new = d["future"] & possible
    with np.load(RAY) as f:

        def ray(key):
            return f[key].reshape(-1, 50, 3)[a[:, None], rr[l]].any(2) & possible

        shooter = ray("target")
        responder = ray("observer")
        both = ray("forward")
        reverse = ray("reverse")
    # Require a blocked current ray, rather than a lost aim cone alone.
    blocked = possible & ~d["fixed"][obs, :, 7].astype(bool)
    subsets = dict(
        shooter=shooter & ~responder,
        responder=responder & ~shooter,
        both=both,
        backward=reverse & ~both,
        neither=~(shooter | responder | both),
    )
    rows = []
    groups = []
    with np.load(FILE) as model:
        for scope, v in subsets.items():
            mask = v & blocked
            use = mask.any(1) & good
            plan = units(dict(r=ids), r, {scope: use})
            target = (new & mask).any(1)
            groups.append(
                dict(
                    scope=scope,
                    n=use.sum(),
                    hits=target[use].sum(),
                    traded=y[use].sum(),
                    pairs=mask[use].sum(),
                    opened=(new & mask)[use].sum(),
                )
            )
            for split in SPLITS:
                val = {}
                for mode in ("react", "forward", "target", "observer", "reverse", "joint"):
                    p = model[split + "_" + mode][obs, :, 0] * mask
                    val[mode] = np.c_[((p - new * mask) ** 2).sum(1), (1 - (1 - p).prod(1) - target) ** 2]
                score(rows, d0, plan, split, "blocked", val, ["open", "any"], "react")
    for suffix, arr in [("trigger", rows), ("groups", groups)]:
        pd.DataFrame(arr).to_csv(OUT / ("crocoiteeuclaseazurite" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
