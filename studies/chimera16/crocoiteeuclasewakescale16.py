"""Compare update strengths and probability components for next victim, shooter survival and winner prediction."""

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
    units,
    variants,
)
from crocoiteeuclasewakeduel16 import store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(store("net")) as ray,
        np.load(store("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            keep, prior, t, base, health, p, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            ref = integrate(t, prior)
            groups = units(dict(r=ids), r, dict(all=keep))
            vals = {}

            oldp = ray[f"{split}_0_turn"]
            newp = ray[f"{split}_32_turn"]

            def evalrisk(v, q, health=health, t=t, ref=ref):
                win = shift(health, integrate(t, q), ref, 1)
                return np.c_[costs(a, v), losses(b["win"], win)]

            def side(q, prior=prior):
                return dict(variants(prior, q, a["live"]))["side"]

            vals["previous"] = evalrisk(adjust(prior, newp, oldp, 0.5), side(adjust(prior, newp, oldp, 1)))
            vals["base"] = evalrisk(
                p, side(adjust(prior, f[f"{split}_32_32_dosemotion"], f[f"{split}_32_0_dosemotion"], 1))
            )
            vals["turn75"] = evalrisk(adjust(prior, newp, oldp, 0.75), side(adjust(prior, newp, oldp, 1.5)))
            stale = f[f"{split}_32_0_dosemotion"]
            fresh = f[f"{split}_32_32_dosemotion"]
            vals["base75"] = evalrisk(adjust(prior, fresh, stale, 0.75), side(adjust(prior, fresh, stale, 1.5)))
            for tag in ("combo", "crossfire", "rise", "leadboth"):
                oldp = duel[f"{split}_0_{tag}"]
                newp = duel[f"{split}_32_{tag}"]
                for scale in (0.25, 0.5, 0.65, 0.75, 1):
                    v = adjust(prior, newp, oldp, scale)
                    q = adjust(prior, newp, oldp, 2 * scale)
                    vals[tag + str(round(scale * 100))] = evalrisk(v, side(q))
                    if tag == "combo" and scale == 0.5:
                        for name, part in variants(prior, q, a["live"]):
                            vals["round_" + name] = evalrisk(v, part)
            for tag in ("combo50", "previous", "combo75"):
                score(rows, d, groups, split, "scale", vals, NAMES + ["win", "winlog"], tag)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewakescale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
