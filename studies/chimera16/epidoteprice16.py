"""Epidote. Integrate tactical forecasts over public buy uncertainty.

Fit 3 x 19 prices by purchase, time, direction and fate using training
rows only. For each purchase compare mixtures using player models
versus ledger only, then marginalize using public purchase forecasts.
Add half of this change in log odds to the inferred buy forecast.
Primary strict win Brier for Shift versus Inferred on all next-kill
pauses. Check a separate adjustment after a casualty, then average
the two log-odds adjustments there. Compare winner-only training,
direction, timing and fate substitutions and a product of marginal
laws that discards the dependence of the fight on the buy. No gate
uses the actual next fight, round duration or enemy state.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dolomiteprice16 import joint, pieces
from epidotescore16 import EXTRA, MAIN, OUT, SECOND, SPLITS, TEST, development, index, load, raw
from scipy.special import expit, logit
from sumacbuy16 import evaluate


def forecasts(z, s, second):
    i = index(z)
    w = z["buy_" + s][i].astype(float)
    base = (w * z["value_" + s][i]).sum(1)
    policy = "rival" if second else "next"
    value = z[policy + "_" + s][i].astype(float)
    main, test = (SECOND, EXTRA) if second else (MAIN, TEST)
    key = main[0]
    law = {}
    head = {}
    for k in main + (test if s == "strict" else ()):
        q = raw(z, s, k).astype(float)
        collapsed = q[:, :, :90].reshape(-1, 3, 5, 18).sum(2)
        law[k] = np.concatenate([collapsed, q[:, :, 90:91]], 2).reshape(-1, 19)
        head[k] = (q[:, :, 91] * w).sum(1)
    a, b, c = pieces(law[key])
    x, y, h = pieces(law["ledger"])
    np.testing.assert_allclose(joint(a, b, c), law[key], atol=2e-6)
    law.update(
        time=joint(a, y, h),
        role=joint(x, b, h),
        fate=joint(x, y, c),
        no_role=joint(a, y, c),
        no_clock=joint(x, b, c),
        no_fate=joint(a, b, h),
    )

    def mix(v, independent=False):
        p = v.reshape(-1, 3, 19)
        assert p.min() > -2.0e-6
        np.testing.assert_allclose(p.sum(2), 1, atol=2.0e-6)
        if independent:
            p = (p * w[:, :, None]).sum(1, keepdims=True)
        return (p * value * w[:, :, None]).sum((1, 2)).clip(1.0e-6, 1 - 1.0e-6)

    def update(k, scale=0.5, ind=False):
        change = logit(mix(law[k], ind)) - logit(mix(law["ledger"], ind))
        return expit(logit(base) + scale * change)

    p = dict(
        inferred=base,
        shift=update(key),
        ledger=z["prior_" + s][i],
        full=update(key, 1),
        independent=update(key, ind=True),
        winner=head["winner"],
        joint_head=head[key],
        mixture=mix(law[key]),
    )
    for k in law:
        if k not in (key, "ledger", "winner"):
            p[k] = update(k)
    return p


def main():
    z = load()
    rival = load(True)
    frame = development()[0]
    rows = []
    for s in SPLITS:
        p = forecasts(z, s, False)
        u = forecasts(rival, s, True)
        j = index(rival)
        np.testing.assert_array_equal(p["inferred"][j], u["inferred"])
        p["combined"] = p["shift"].copy()
        u["next"] = p["shift"][j]
        u["combined"] = expit((logit(u["next"]) + logit(u["shift"])) / 2)
        p["combined"][j] = u["combined"]
        for policy, q, i in [("next", p, index(z)), ("rival", u, j)]:
            start = first(2 * z["r"][i] + z["side"][i], z["tick"][i], np.zeros(len(i)), np.ones(len(i), bool))
            tests = [("inferred", "shift"), ("inferred", "combined"), ("shift", "combined"), ("ledger", "combined")]
            tests += [(k, "shift") for k in q if k not in ("shift", "inferred", "combined")]
            tests += [("inferred", k) for k in ("winner", "joint_head", "time", "role", "fate", "mixture", "full")]
            groups = dict(all=np.arange(len(i)), first=start)
            if s == "strict":
                groups.update(
                    tied=np.flatnonzero(z["counts"][i, 0] == z["counts"][i, 1]), quiet=np.flatnonzero(z["quiet"][i])
                )
            for name, a in groups.items():
                r = i[a]
                evaluate(
                    rows,
                    s,
                    policy,
                    name,
                    frame.iloc[z["r"][r]].reset_index(drop=True),
                    z["win"][r].astype(float),
                    {k: v[a] for k, v in q.items()},
                    tests if name == "all" else tests[:4],
                    np.ones(len(r)),
                )
            np.savez(
                OUT / f"epidoteprice-{s}-{policy}-local.npz", r=z["r"][i], tick=z["tick"][i], side=z["side"][i], **q
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "epidoteprice.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='inferred' and model=='shift'").to_string(index=False))


if __name__ == "__main__":
    main()
