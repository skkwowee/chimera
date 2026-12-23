"""Time since detonation versus persistent flags on the same landmarks."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import (
    NAMES,
    OUT,
    TAIL,
    adjust,
    baseline,
    costs,
    integrate,
    losses,
    matched,
    old,
    score,
    shift,
    spread,
    table,
    units,
)
from crocoiteeuclasesablefit16 import CLOCKS, SPLITS, TAGS, load, local, path


def forecast(f, split, h, prior, tags=TAGS):
    k = f"{split}_{h}_"
    return {j: adjust(prior, f[k + str(h) + "_" + j], f[k + "0_" + j], 0.5) for j in tags}


def scopes(d, a, h, keep):
    k = str(h) + "_"
    live = a["live"]
    recent = (d[k + "age"] < h) & (d[k + "remain"] > 0) & live
    expiry = (d["0_remain"] > 0) & (d[k + "remain"] == 0) & live
    persistent = (d[k + "report"] > 0) & (d[k + "remain"] == 0) & live
    flash = ((d["0_remain"] > 0) | (d[k + "remain"] > 0)) & live
    return dict(
        all=keep,
        recent=keep & recent.any(1),
        expiry=keep & expiry.any(1),
        stale=keep & persistent.any(1),
        flash=keep & flash.any(1),
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(local("fit")) as f,
        np.load(local("data")) as bank,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
    ):
        for split in SPLITS:
            for h in CLOCKS:
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                initial, prior = baseline(g[split] * 1.025, h)
                pred = forecast(f, split, h, prior)
                pred["prior"] = prior
                groups = units(dict(r=ids), r, scopes(bank, a, h, keep))
                ref = integrate(t, initial)
                anchor = tail[split + "_finish"]
                values = {}
                for j, p in pred.items():
                    v = shift(anchor, integrate(t, p), ref, 1)
                    values[j] = np.c_[costs(a, p), losses(b["win"], v)]
                for target in ("dose", "dosemotion"):
                    keys = (
                        ("raw", "none", "timed", "strong", "dose", "rotate", "team", "lag", "flag", "prior")
                        if target == "dose"
                        else ("rawmotion", "nonemotion", "dosemotion", "rotatemotion", "response", "dose", "prior")
                    )
                    score(
                        rows,
                        d,
                        groups,
                        split,
                        "tick" + str(h),
                        {j: values[j] for j in keys},
                        NAMES + ["win", "winlog"],
                        target,
                    )
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesabletest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
