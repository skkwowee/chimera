"""Dolomite. Is the direction of the *next* kill useful for win?

Ledger is Citrine's public economy and friendly equipment baseline.
Use 19 fitted win estimates by time, direction and killer fate or
no unique next gun death. Train prices within each permissible fold.
On held pauses, integrate them under both the full neural forecast
and the same network with ledger-only observations. Add half the
difference in logits of these two mixtures to the original baseline.
Never average predictions with the other side. Primary strict paired
binary Brier for Shift against Ledger. Compare direct winner, joint
training, pure mixture, full shift and the same update after swapping
only the timing, role or fate subdistributions. The main estimator
requires neither future observations nor later round duration.
All prices are associations with results on development games only.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dolomitenet16 import MAIN, OUT, SPLITS, TEST, load, path
from history16 import development
from scipy.special import expit, logit
from sumacbuy16 import evaluate


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for name in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[name], f[name])
        p = f["pred"]
    return np.c_[p[:, :90].reshape(-1, 5, 18).sum(1), p[:, 90]].astype(float), p[:, 91].astype(float)


def pieces(v):
    raw = v[:, :18].reshape(-1, 3, 2, 3)
    time = raw.sum((2, 3))
    direction = raw.sum(3) / time[:, :, None].clip(1.0e-12)
    fate = raw / raw.sum(3, keepdims=True).clip(1.0e-12)
    return time, direction, fate


def joint(t, d, f):
    return np.c_[(t[:, :, None, None] * d[:, :, :, None] * f).reshape(-1, 18), 1 - t.sum(1)]


def forecasts(z, s):
    price = z["prices_" + s]
    base = z["prior_" + s]

    def mixture(v):
        assert (v >= -1.0e-6).all()
        np.testing.assert_allclose(v.sum(1), 1, atol=2.0e-6)
        return (price * v).sum(1).clip(1.0e-6, 1 - 1.0e-6)

    law = {}
    head = {}
    for key in MAIN + (TEST if s == "strict" else ()):
        law[key], head[key] = read(z, s, key)
    a, b, c = pieces(law["chain"])
    x, y, w = pieces(law["ledger"])
    np.testing.assert_allclose(joint(a, b, c), law["chain"], atol=1.0e-6)
    law.update(
        time=joint(a, y, w),
        role=joint(x, b, w),
        fate=joint(x, y, c),
        no_role=joint(a, y, c),
        no_clock=joint(x, b, c),
        no_fate=joint(a, b, w),
    )
    prior = logit(mixture(law["ledger"]))

    def update(k, alpha=0.5):
        return expit(logit(base) + alpha * (logit(mixture(law[k])) - prior))

    p = dict(
        ledger=base,
        shift=update("chain"),
        full=update("chain", 1),
        joint_head=head["chain"],
        winner=head["winner"],
        mixture=mixture(law["chain"]),
    )
    for key in law:
        if key not in ("chain", "ledger", "winner"):
            p[key] = update(key)
    np.savez(OUT / f"dolomiteprice-{s}-local.npz", r=z["r"], side=z["side"], tick=z["tick"], **p)
    return p


def main():
    z = load()
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    rows = []
    clock = 2 * z["r"] + z["side"]
    start = first(clock, z["tick"], np.zeros(len(clock)), np.ones(len(clock), bool))
    for s in SPLITS:
        p = forecasts(z, s)
        tests = [(k, "shift") for k in p if k != "shift"]
        tests += [("ledger", k) for k in ("full", "joint_head", "winner", "mixture", "role", "time", "fate")]
        groups = dict(all=np.arange(len(d)), first=start)
        if s == "strict":
            groups.update(quiet=np.flatnonzero(z["quiet"]), tied=np.flatnonzero(z["counts"][:, 0] == z["counts"][:, 1]))
        for name, j in groups.items():
            evaluate(
                rows,
                s,
                "friendly",
                name,
                d.iloc[j].reset_index(drop=True),
                z["win"][j].astype(float),
                {k: v[j] for k, v in p.items()},
                tests if name == "all" else tests[:6],
                np.ones(len(j)),
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "dolomiteprice.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='ledger' and model=='shift'").to_string(index=False))


if __name__ == "__main__":
    main()
