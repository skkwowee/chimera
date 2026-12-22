"""Feldspar. Replace the first kill with the earlier first damage forecast.

Strict win Brier versus Epidote Tactical. Train ledger win logits by
first damage time, direction and fate. For a support sensitivity, drop
the time and fate detail of received damage in favor of whether a
helper responds, gets a kill, trades and lives. Use Chronology's
probability for each wounded teammate and Chain's response law given
that teammate. Keep the conditional support law fixed in the comparison
with a ledger-only estimate of the wound. Integrate and apply half of
the difference in mixture logits to the same neutral equipment model.
Compare to the original tactical adjustment, winner-only fit and a
simple average in log odds. The support and kill adjustments are
alternative forecasts of overlapping events.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from citrinevalue16 import logistic, scale
from feldsparscore16 import OUT, SPLITS, combine, development, load, read
from scipy.special import expit, logit
from sumacbuy16 import evaluate


def states(v, helped=None):
    q = v[:, :180].reshape(-1, 5, 3, 2, 6).sum(1)
    null = 1 - q.sum((1, 2, 3))
    if helped is None:
        return np.c_[q.reshape(-1, 36), null]
    response = helped.reshape(-1, 25, 6).sum(1)
    other = q[:, :, 1].sum((1, 2)) - response.sum(1)
    return np.c_[q[:, :, 0].reshape(-1, 18), response, other, null]


def prices(z, s, y):
    x = z["ledger"]
    out = np.zeros_like(y)
    k = y.shape[1]
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        a = scale(x, tr)(x)
        b = logistic(np.c_[a[tr], 4 * y[tr]].astype("f"), z["win"][tr].astype("f"))
        out[te] = expit((a[te] @ b[:-k])[:, None] + 4 * b[-k:])
    return out


def forecasts(z, s):
    with np.load(OUT / f"epidoteblend-{s}-local.npz") as f:
        for field in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[field], f[field])
        base = f["neutral"]
        p = dict(neutral=base, tactical=f["tactical"])
    a = read(z, s, "chronology")
    b = read(z, s, "ledger")
    c = read(z, s, "chain", True)
    target = np.eye(181)[z["code"]]
    value = prices(z, s, states(target))
    response = prices(z, s, states(target, np.eye(151)[z["case"], :150]))

    def odds(v, price=value):
        assert v.min() >= -2e-6
        np.testing.assert_allclose(v.sum(1), 1, atol=2e-6)
        return logit((v * price).sum(1).clip(1e-6, 1 - 1e-6))

    def offset(x, y):
        return expit(logit(base) + 0.5 * (x - y))

    ordinary = odds(states(b))
    p["hit"] = offset(odds(states(a)), ordinary)
    p["assist"] = offset(odds(states(a, combine(a, c)), response), odds(states(b, combine(b, c)), response))
    p["blend"] = expit((logit(p["hit"]) + logit(p["tactical"])) / 2)
    p["winner"] = read(z, s, "winner")[:, 181]
    p["joint_head"] = a[:, 181]
    for k in ("direct", "motion", "basic", "parallel") + (("wrong", "peer", "prior", "team") if s == "strict" else ()):
        p[k] = offset(odds(states(read(z, s, k))), ordinary)
    return p


def main():
    z = load()
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    rows = []
    clock = z["r"] * 2 + z["side"]
    start = first(clock, z["tick"], np.zeros(len(clock)), np.ones(len(clock), bool))
    for s in SPLITS:
        p = forecasts(z, s)
        tests = [
            ("tactical", "hit"),
            ("neutral", "hit"),
            ("tactical", "blend"),
            ("hit", "assist"),
            ("neutral", "assist"),
        ]
        tests += [(k, "hit") for k in p if k not in ("hit", "neutral", "assist", "tactical")]
        for name, i in dict(all=np.arange(len(d)), first=start, quiet=np.flatnonzero(z["quiet"])).items():
            evaluate(
                rows,
                s,
                "friendly",
                name,
                d.iloc[i].reset_index(drop=True),
                z["win"][i].astype(float),
                {k: v[i] for k, v in p.items()},
                tests if name == "all" else tests[:5],
                np.ones(len(i)),
            )
        np.savez(OUT / f"feldsparprice-{s}-local.npz", r=z["r"], tick=z["tick"], side=z["side"], **p)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "feldsparprice.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='tactical' and model=='hit'").to_string(index=False))


if __name__ == "__main__":
    main()
