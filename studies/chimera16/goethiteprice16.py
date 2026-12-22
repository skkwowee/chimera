"""Goethite. Combine prior form with coverage of likely approaches.

Add Braunite Pair to Full. Primary contrast against Full. Recompute
the adjustment in each predicted loss set, using only remaining
pairs and threats. Compare static, surviving pair and simple retained
shares. Transfer the integrated logit change at fixed prices. The
original angles persist in each branch. No future observation enters
the forecast. Exploratory development-only analysis.
"""

import numpy as np
import pandas as pd
from braunitebridge16 import reserves
from brauniteprice16 import (
    BITS,
    BRIDGE,
    IDS,
    OUT,
    PRICE,
    assess,
    development,
    equal,
    expit,
    gather,
    law,
    odds,
    perturb,
    sample,
)
from braunitestage16 import CACHE
from goethitefield16 import FILE as FIELD

FILE = CACHE / "goethiteprice-site-local.npz"


def integrate(z, s, field, quiet):
    q = law(z, s)
    a = gather(PRICE, z, s)
    result = []
    for start in range(0, len(q), 512):
        j = slice(start, start + 512)
        prob = q[j].astype(float)
        base = a["offset"][j][:, IDS] + a["slot"][j] @ BITS.T
        pair = field["grid"][j]
        fixed = pair[:, :1]
        reserve = quiet[j] @ (1 - BITS.T)
        kept = field["share"][j] @ (1 - BITS.T)
        mods = dict(
            none=0,
            static=fixed,
            remain=pair,
            shares=kept,
            loss=fixed - pair,
            extra=fixed + pair,
            twice=2 * pair,
            safe=reserve + pair,
            strong=2 * reserve + pair,
            held=pair * ((IDS % 6 - IDS // 6) == 0),
        )
        result.append({k: (prob * expit(base + v)).sum(1) for k, v in mods.items()})
    return {k: np.concatenate([a[k] for a in result]) for k in result[0]}


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    with np.load(FIELD) as file:
        field = dict(file)
    for k in ("r", "tick"):
        np.testing.assert_array_equal(z[k], field[k])
    quiet = reserves(z)[0]["focus"]
    pair = field["pair"]
    signed = quiet.sum(1)
    carry = z["kit"][:, :, 0].any(1)
    save = {k: z[k] for k in ("r", "tick")}
    rows = []
    for s in ("strict", "teams", "maps"):
        prior = gather(BRIDGE, z, s)
        mixed = integrate(z, s, field, quiet)
        full = prior["full"]
        pred = {
            k: perturb(prior["sum"] if k in ("safe", "strong") else full, odds(v) - odds(mixed["none"]))
            for k, v in mixed.items()
            if k != "none"
        }
        pred.update(prior)
        pred.update({k: perturb(full, field[k]) for k in ("pair", "earlier", "wrong", "reverse", "clear")})
        pred.update(
            carry=perturb(full, pair * carry),
            old=perturb(prior["focus"], pair),
            both=perturb(full, pair + signed),
            half_pair=perturb(full, pair / 2),
            alone=perturb(prior["sum"], pair),
        )
        if s == "strict":
            np.testing.assert_allclose(((pred["old"] - z["win"]) ** 2).mean(), 0.128104, atol=6e-7)
        assess(rows, z, frame, s, "win", z["win"], pred, ["pair", "remain"])
        equal(rows, z, frame, s, pred, "pair")
        for key, m in (
            ("local", abs(pair) > 0.001),
            ("carried", carry),
            ("loose", ~carry),
            ("agree", pair * signed > 0),
            ("oppose", pair * signed < 0),
        ):
            assess(
                rows,
                dict(r=z["r"][m]),
                frame.iloc[m],
                s,
                key,
                z["win"][m],
                {k: pred[k][m] for k in ("full", "pair", "old", "wrong", "static", "remain", "strong", "clear")},
                ["pair"],
            )
        print(s, {k: round(float(((v - z["win"]) ** 2).mean()), 7) for k, v in pred.items()}, flush=True)
        save.update({s + "_" + k: pred[k] for k in ("full", "pair", "static", "remain", "both", "strong", "carry")})
    pd.DataFrame(rows).to_csv(OUT / "goethiteprice.csv", index=False, float_format="%.10f")
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
