"""Dioptase. Estimate value of survivor health and control near the site.

Fit compact matched logistic models of the round result given
casualty counts, with and without actual survivor resources. Use
only training labels. Save the held log odds differences before
inserting any forecasts. The two-second health label uses the last
sample through round end. The site is chosen by the current carrier
or T approach. At five missing endpoint poses use the same earlier
HP observation as Dioptase and the impact position as in Access.
Development spectators only.
"""

import numpy as np
from dioptasescore16 import data
from dioptasevalue16 import OUT, SPLIT, estimate, prepare, sample, v


def path(s):
    return OUT / f"dioptasefit-{s}-local.npz"


def features(health, arrive, alive, gear):
    # Health is in hundreds. Scale to roughly one rifle hit.
    q = health - 0.75 * alive
    return np.stack([2 * q, 2 * q * gear, 2 * health * arrive, 2 * alive * arrive], -1)


def contrast(x):
    return x[..., :5, :].sum(-2) - x[..., 5:, :].sum(-2)


def fit(z, x, ctx, state, grid, s):
    t = z["t"]
    y = z["y"]
    n = len(y)
    truth = grid[np.arange(n), state]
    gear = (t["pos"][:, :, 3, 7] / 5000).clip(0, 1.5)
    term = contrast(features(z["last"], x["arrived"], x["survive"], gear))
    arrival = {k: np.zeros((n, 10)) for k in x["design"]}
    table = np.zeros((n, 36))
    out = {"gear": gear, "current": x["current"], "target": x["arrived"], "site": x["site"], "e": t["e"]}
    for name, k in [("hp", 2), ("joint", 4)]:
        out[name] = np.zeros((n, 36))
        out[name + "_weight"] = np.zeros((n, k))
    for a, b in zip(*v.splits(z["d"], t, s), strict=True):
        for k, h in estimate(x, a, b).items():
            arrival[k][b] = h
        u = v.intercept(v.design(ctx, a))
        matrix = np.c_[u[a], truth[a]]
        beta = v.fit(matrix, y[a], 300)

        def logits(w, u=u, b=b):
            return (u[b] @ w[: u.shape[1]])[:, None] + grid[b] @ w[u.shape[1] :]

        table[b] = logits(beta)
        for name, k in [("hp", 2), ("joint", 4)]:
            extra = v.fit(np.c_[matrix, term[a, :k]], y[a], 300)
            out[name][b] = logits(extra[:-k]) - table[b]
            out[name + "_weight"][b] = extra[-k:]
    out.update(arrival)
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def main():
    z = data()
    x = sample(z)
    _, _, ctx, state, grid, _ = prepare(z)
    ctx = np.c_[ctx, x["ctx"]]
    for s in SPLIT:
        out = fit(z, x, ctx, state, grid, s)
        if path(s).exists():
            with np.load(path(s)) as f:
                for k, a in out.items():
                    np.testing.assert_array_equal(f[k], a)
        else:
            np.savez(path(s), **out)
        print(s, out["joint_weight"].mean(0), flush=True)


if __name__ == "__main__":
    main()
