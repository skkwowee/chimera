"""Braunite. Price which reserves could still support the site in five seconds.

Compare Carry against Static. Inside each predicted loss set, adjust
Tantalite conditional win odds using only quiet players who would still
be alive. Static uses all currently living reserves within each branch.
Transfer the integrated change in log odds to Sum. No future site, poses
or losses enter the forecasts. Full applies the current adjustment
outside the integral. All tests are development exploration.
"""

import numpy as np
import pandas as pd
from braunitebridge16 import FILE as BRIDGE
from braunitebridge16 import equal, perturb, reserves
from braunitescore16 import BITS, IDS, OUT, assess, development, gather, law, sample
from braunitestage16 import FILE as STAGE
from scipy.special import expit, logit
from tantaliteprice16 import FILE as PRICE


def odds(q):
    return logit(q.clip(1e-6, 1 - 1e-6))


def integrate(z, s, signals, shift):
    q = law(z, s)
    a = gather(PRICE, z, s)
    parts = []
    for start in range(0, len(q), 512):
        j = slice(start, start + 512)
        prob = q[j].astype(float)
        base = a["offset"][j][:, IDS] + a["slot"][j] @ BITS.T
        carry = signals["focus"][j] @ (1 - BITS.T)
        static = signals["focus"][j].sum(1, keepdims=True)
        alt = signals["rotated"][j] @ (1 - BITS.T)
        parity = (IDS % 6 - IDS // 6) == 0
        strength = signals["strength"][j] @ (1 - BITS.T)
        mods = dict(
            none=0,
            static=static,
            carry=carry,
            reinforce=2 * carry,
            missing=static - carry,
            rotated=alt,
            weighted=strength,
            wrong=signals["other"][j] @ (1 - BITS.T),
            live=signals["all_live"][j] @ (1 - BITS.T),
            even=carry * parity,
            unequal=carry * ~parity,
            risk=2 * carry - static,
            delayed=static + carry,
            joint_shift=carry + shift[j, None],
            no_site=shift[j, None],
        )
        parts.append({k: (prob * expit(base + v)).sum(1) for k, v in mods.items()})
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    signals, quiet, dist, p = reserves(z)
    rows = []
    for s in ("strict", "teams", "maps"):
        prior = gather(BRIDGE, z, s)
        stages = gather(STAGE, z, s)
        f = stages["first"][:, 46]
        base = prior["sum"]
        shift = odds(base) - odds(f)
        mixed = integrate(z, s, signals, shift)
        np.testing.assert_allclose(mixed["none"], f, atol=2e-6)
        preds = {
            k: perturb(base, odds(v) - odds(mixed["none"]))
            for k, v in mixed.items()
            if k not in ("none", "joint_shift", "no_site")
        }
        preds.update(prior)
        preds.update(
            adjusted=mixed["joint_shift"],
            unadjusted=mixed["no_site"],
            expected=perturb(base, (signals["focus"] * (1 - stages["first"][:, 36:46])).sum(1)),
            first=perturb(base, (signals["focus"] * (1 - stages["first"][:, 50:60])).sum(1)),
        )
        assess(rows, z, frame, s, "win", z["win"], preds, ["carry", "reinforce"])
        equal(rows, z, frame, s, preds, "carry")
        print(s, {k: round(float(((v - z["win"]) ** 2).mean()), 7) for k, v in preds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "brauniteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
