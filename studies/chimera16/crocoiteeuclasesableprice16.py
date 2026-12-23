"""Compare direct team changes to side-only and individual risk at the same time."""

import numpy as np
import pandas as pd
from crocoiteeuclasereednet16 import file
from crocoiteeuclasereedside16 import variants
from crocoiteeuclasesabletest16 import (
    CLOCKS,
    OUT,
    SPLITS,
    TAIL,
    baseline,
    forecast,
    integrate,
    load,
    local,
    losses,
    matched,
    old,
    path,
    score,
    shift,
    spread,
    table,
    units,
)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(local("fit")) as f,
        np.load(local("direct")) as direct,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as reed,
    ):
        for split in SPLITS:
            for h in CLOCKS:
                k = f"{split}_{h}_"
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                initial, prior = baseline(g[split] * 1.025, h)
                ref = integrate(t, prior)
                anchor = shift(tail[split + "_finish"], ref, integrate(t, initial), 1)
                pred = forecast(f, split, h, prior, ("raw", "none", "dose", "dosemotion", "rawmotion", "response"))
                groups = units(dict(r=ids), r, dict(all=keep))
                vals = dict(survival=anchor, health=shift(anchor, reed[k + "health"], reed[k + "old"], 0.5))
                for tag, p in pred.items():
                    side = dict(variants(prior, p, a["live"]))["side"]
                    v = shift(anchor, integrate(t, side), ref, 1)
                    now = direct[k + str(h) + "_" + tag]
                    earlier = direct[k + "0_" + tag]
                    vals["side_" + tag] = v
                    vals["all_" + tag] = shift(anchor, integrate(t, p), ref, 1)
                    vals["direct_" + tag] = shift(anchor, now, earlier, 0.5)
                    vals["mix_" + tag] = (v + vals["direct_" + tag]) / 2
                    vals["hp_" + tag] = shift(v, reed[k + "health"], reed[k + "old"], 0.5)
                values = {j: losses(b["win"], v) for j, v in vals.items()}
                for target in ("side_dosemotion", "survival", "direct_dosemotion"):
                    score(rows, d, groups, split, "tick" + str(h), values, ["win", "log"], target)
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesableprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
