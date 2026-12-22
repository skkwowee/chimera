"""Epidote. Integrate public purchase probabilities and gun events.

Development only. Refit Dolomite's ordered purchase regressions in
each training pool. Record only predictions from the held partition.
The observed opposing freeze bucket is a training label only. For
each possible bucket compute win probabilities with a public ledger
and with an additional event term, using the same ridge penalty as
Dolomite. Keep the 18 timing x direction x fate paths plus null.
Fit the rival price only on pauses following a friendly loss.
Never condition held forecasts on actual purchases or future events.
"""

import numpy as np
from dolomiteanchor16 import load as rival
from dolomitebank16 import OUT, SPLITS
from dolomitebank16 import load as source
from dolomitevalue16 import align, announced, development, ingredients, logistic, past, scale, target
from scipy.special import expit

BANK = OUT / "epidotebank-local.npz"


def load(second=False):
    z = rival() if second else source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def fit(z, other, s, x, expanded, q):
    y = z["win"].astype("f")
    dist = np.zeros_like(q)
    base = np.zeros_like(q)
    prices = {}
    events = {}
    for key, v in [("next", z), ("rival", other)]:
        c = v["code"]
        prices[key + "_" + s] = np.zeros((len(y), 3, 19), "f")
        events[key] = np.eye(19, dtype="f")[np.where(c == 90, 18, c % 18)]
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        a = scale(expanded, tr)(expanded)
        u = q[tr]
        w = np.stack([logistic(a[tr], 1 - u[:, 0]), logistic(a[tr], u[:, 2])], 1)
        hi, lo = np.sort(expit(a[te] @ w), axis=1)[:, ::-1].T
        dist[te] = np.c_[1 - hi, hi - lo, lo]
        l = scale(x, tr)(x)
        beta = logistic(np.c_[l[tr], 4 * u], y[tr])
        base[te] = expit((l[te] @ beta[:-3])[:, None] + 4 * beta[-3:])
        for key, values in events.items():
            j = tr if key == "next" else tr & other["use"]
            k = te if key == "next" else te & other["use"]
            design = scale(x, j)(x)
            b = logistic(np.c_[design[j], 4 * q[j], 4 * values[j]], y[j])
            prices[key + "_" + s][k] = expit((design[k] @ b[:-22])[:, None, None] + 4 * b[-22:-19, None] + 4 * b[-19:])
    np.testing.assert_allclose(dist.sum(1), 1, atol=1e-6)
    pred = (dist.astype(float) * base).sum(1)
    brier = ((y - pred) ** 2).mean()
    reference = dict(strict=0.1446417573, teams=0.1424196055, maps=0.1431917781)
    print(s, brier, flush=True)
    assert abs(brier - reference[s]) < 1.0e-7
    return {"buy_" + s: dist, "value_" + s: base, **prices}


def main():
    z = source()
    other = rival()
    d = development()[0]
    ev, level = align()
    cards = announced(z, ev, level)
    history = past(d, z, ev, level)
    x = ingredients(d, z, z["counts"])["ledger"]
    np.testing.assert_array_equal(z["ledger"], x.astype("f"))
    expanded = np.c_[x, history, cards[:, 0]]
    q = target(z)
    result = {k: z[k] for k in ("r", "tick", "side")}
    result["public"] = expanded[:, x.shape[1] :].astype("f")
    for s in SPLITS:
        result.update(fit(z, other, s, x, expanded, q))
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
