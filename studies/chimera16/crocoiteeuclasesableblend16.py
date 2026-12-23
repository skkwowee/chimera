"""Does the side update survive a health-only benchmark and negative controls?"""

import numpy as np
import pandas as pd
from crocoiteeuclasereednet16 import file
from crocoiteeuclasereedscore16 import update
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
        np.load(file("net")) as base,
    ):
        for split in SPLITS:
            for h in CLOCKS:
                k = f"{split}_{h}_"
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                initial, prior = baseline(g[split] * 1.025, h)
                ref = integrate(t, prior)
                anchor = shift(tail[split + "_finish"], ref, integrate(t, initial), 1)
                hp = shift(anchor, reed[k + "health"], reed[k + "old"], 0.5)
                pred = forecast(
                    f, split, h, prior, ("rawmotion", "dosemotion", "nonemotion", "rotatemotion", "dose", "response")
                )
                other = update(base, split, h, prior)
                for j in ("new", "wrong", "nohealth", "health", "geometry"):
                    pred[j] = other[j]
                vals = dict(
                    survival=anchor,
                    hp=hp,
                    direct=shift(anchor, direct[k + str(h) + "_dosemotion"], direct[k + "0_dosemotion"], 0.5),
                )
                for tag, p in pred.items():
                    side = dict(variants(prior, p, a["live"]))["side"]
                    zprice = integrate(t, side)
                    vals[tag] = shift(hp, zprice, ref, 1)
                    if tag == "dosemotion":
                        vals["only"] = shift(anchor, zprice, ref, 1)
                        vals["reverse"] = shift(hp, zprice, ref, -1)
                        vals["half"] = shift(hp, zprice, ref, 0.5)
                        vals["extra"] = shift(hp, zprice, ref, 1.5)
                        vals["doublehp"] = shift(vals[tag], reed[k + "health"], reed[k + "old"], 0.5)
                unchanged = ~a[str(h) + "_damage"].any(1)
                groups = units(dict(r=ids), r, dict(all=keep, unchanged=keep & unchanged, damage=keep & ~unchanged))
                values = {j: losses(b["win"], v) for j, v in vals.items()}
                score(rows, d, groups, split, "tick" + str(h), values, ["win", "log"], "dosemotion")
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesableblend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
