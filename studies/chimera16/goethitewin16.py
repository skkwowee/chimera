"""Goethite. What do named replies add to a round forecast?

Estimate conditional T win from the currently observed state and
original killer, victim and trade. Add strength lost when a trader
is subsequently killed, plus equipment, current danger, quiet reserve
and shared angle credit of the trader. Average over all 551 branches
including no first kill. Compare to collapsing the exact same law to
101 outcomes. No held victim or trader indexes a forecast. Development.
"""

import numpy as np
import pandas as pd
from aragonitefeatures16 import rotate
from braunitebridge16 import reserves
from goethitechain16 import SLOT, outcomes
from goethitefield16 import FILE as FIELD
from goethiteprice16 import FILE as PAIR
from goethitescore16 import OUT, assess, development, forecasts, gather, sample
from phosgenitevalue16 import SIGN
from tantaliteprice16 import FILE as OLD
from tantaliteprice16 import context, expit, groups, intervention, logistic, match, standard

LABEL = np.arange(551)
RETURN = (LABEL % 11 < 10) & (LABEL < 550)
LOST = RETURN & (LABEL % 11 % 2 == 1)
HELP = np.where(RETURN, SLOT[(LABEL // 11).clip(max=49), ((LABEL % 11) // 2).clip(max=4)], 0)
REDUCE = np.where(LABEL == 550, 100, LABEL // 11 * 2 + RETURN)


def values(z, body, danger):
    with np.load(FIELD) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        share = f["share"]
    reserve = reserves(z)[0]["focus"]
    return (
        np.stack(
            [
                np.broadcast_to(SIGN, share.shape),
                SIGN * body,
                SIGN * body * danger,
                SIGN * z["kit"][:, :, 0],
                share * 3,
                reserve * 5,
            ],
            2,
        )
        * 2.0
    )


def estimates(z, cv, x, effect, chosen, slot):
    j = np.arange(len(z["r"]))
    y = z["win"]
    e = effect[j, REDUCE[chosen]]
    player = slot[j, HELP[chosen]]
    a = player * RETURN[chosen, None]
    b = player * LOST[chosen, None]
    reg = np.c_[e, b, a[:, 1:]]
    v = np.empty((len(x), 101))
    extra = np.zeros((len(x), 10, 2))
    for tr, te in zip(*cv, strict=True):
        f = standard(x, tr)
        f[:, 26:] *= 0.5
        m = f.shape[1]
        beta = logistic(np.c_[f[tr], reg[tr]], y[tr], penalty=125)
        v[te] = (f[te] @ beta[:m])[:, None] + effect[te] @ beta[m : m + 11]
        extra[te, :, 0] = slot[te, :, 1:] @ beta[-5:]
        extra[te, :, 1] = slot[te] @ beta[m + 11 : m + 17]
    return v, extra


def main():
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    chosen = outcomes(z)
    np.testing.assert_array_equal(REDUCE[chosen], match(z))
    np.testing.assert_array_equal(HELP[chosen[z["trade"]]], z["back"][z["trade"]])
    x, body, danger = context(z, d)
    effect = intervention(z, body, danger)
    slot = values(z, body, danger)
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        v, extra = estimates(z, cv, x, effect, chosen, slot)
        old = gather(OLD, z, s)
        base = old["pair"][:, REDUCE]
        raw = v[:, REDUCE]

        def likelihood(a, raw=raw):
            return expit(raw + a[:, HELP, 0] * RETURN + a[:, HELP, 1] * LOST)

        full = likelihood(extra)
        wrong = likelihood(np.take_along_axis(extra, rotate(z["live"])[:, :, None], axis=1))
        y = z["win"]
        preds = dict(current=old["base"], pair=gather(PAIR, z, s)["pair"])
        for stage, name, law in forecasts(z, s):
            if name not in ("chain", "hit", "shot", "direct", "uniform", "solo"):
                continue
            key = stage + "_" + name
            q = law.reshape(len(y), 550)

            def integrate(w, q=q):
                return (q * w[:, :550]).sum(1) + (1 - q.sum(1)) * w[:, 550]

            preds[key] = integrate(full)
            preds[key + "_old"] = integrate(base)
            if name in ("chain", "hit", "direct"):
                preds[key + "_swap"] = integrate(wrong)
        assess(rows, z, frame, s, "win", y, preds, ["first_chain", "reply_hit", "reply_direct"])
        print(s, {k: round(float(((v - y) ** 2).mean()), 7) for k, v in preds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "goethitewin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
