"""Test pair forecasts against the newly fitted 250 ms reciprocal aim baseline."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import NAMES, adjust, costs
from crocoiteeuclaseumberprice16 import (
    OUT,
    SPLITS,
    TAIL,
    file,
    integrate,
    load,
    local,
    losses,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    tilt,
    units,
    variants,
)
from crocoiteeuclasewakeopen16 import store
from crocoiteeuclasewaketransfer16 import signals


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(store("early")) as early,
        np.load(store("open")) as pairs,
        np.load(store("curve")) as curve,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            keep, prior, t, base, health, p, _ = refs(
                b, a, split, 16, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            ref = integrate(t, prior)
            strong = adjust(prior, f[f"{split}_16_16_dosemotion"], f[f"{split}_16_0_dosemotion"], 1)
            groups = units(dict(r=ids), r, dict(all=keep))
            vals = {}

            def evaluate(v, q, t=t, prior=prior, ref=ref, health=health):
                side = dict(variants(prior, q, a["live"]))["side"]
                win = shift(health, integrate(t, side), ref, 1)
                return np.c_[costs(a, v), losses(b["win"], win)]

            vals["base"] = evaluate(p, strong)
            cues = signals(b, pairs, curve, split)
            for name in ("f7", "both", "lead"):
                start = early[f"{split}_0_{name}"]
                end = early[f"{split}_16_{name}"]
                v = adjust(prior, end, start, 0.5)
                q = adjust(prior, end, start, 1)
                vals[name] = evaluate(v, q)
                if name != "both":
                    continue
                for tag in (
                    "open",
                    "cone",
                    "fixed",
                    "duel",
                    "duelwrong",
                    "move",
                    "dueldelta",
                    "wrongmove",
                    "imbalance",
                    "activity",
                ):
                    x = cues[tag]
                    for weight in (1, 2):
                        vals[tag + str(weight)] = evaluate(tilt(v, x, weight), tilt(q, x, weight))
                for key in ("when", "who", "within", "side", "wrongside"):
                    v2 = dict(variants(v, tilt(v, cues["duel"], 1), a["live"]))[key]
                    q2 = dict(variants(q, tilt(q, cues["duel"], 1), a["live"]))[key]
                    vals[key] = evaluate(v2, q2)
            for tag in ("both", "duel1"):
                score(rows, d, groups, split, "bridge", vals, NAMES + ["win", "winlog"], tag)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewakebridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
