"""Ulmus. Refit Tupelo Context inside each development training fold.

Cache priors for supervising all ten players at +16. The first two
are the win logit and projected casualty balance from Tupelo Price.
Also estimate a conditional logit for each possible future balance
using training outcomes. A side losing its last member can still win
after planting. No deterministic outcome rule. Recompute over the
entire sample within every fold, then use only that fold's test rows.
"""

import numpy as np
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from history16 import OUT
from inletrole16 import fit, intercept
from scipy.special import expit
from tupeloprice16 import terms
from tupelovalue16 import setup

PRIOR = OUT / "ulmusprior-local.npz"
STATES = np.arange(-5, 6)


def build(z, s, clean=False):
    d, r, t, ok, y = [z[k] for k in ("d", "r", "t", "ready", "y")]
    true = terms(t)[:, 0]
    masks = folds(d, r, s)
    dest = "ulmusvalue" if clean else "tupelovalue"
    with np.load(OUT / f"{dest}-{s}-local.npz") as f:
        base = f["clean_context" if clean else "direct"]
        np.testing.assert_array_equal(f["e"], t["e"])
    no = np.minimum(z["count"][:, 0], z["count"][:, 1])
    gap = np.diff(z["count"], axis=1).ravel()

    def change(balance):
        return np.c_[balance * 4, np.sign(balance) * 2, balance / (1 + no) * 4, gap * abs(balance)]

    records = []
    for tr, te in zip(*folds(d, np.arange(len(d)), s), strict=True):
        if not te[r].any():
            continue
        i = len(records)
        np.testing.assert_array_equal(masks[0][i], tr[r])
        np.testing.assert_array_equal(masks[1][i], te[r])
        if clean:
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        a = tr[r] & ok
        b = te[r] & ok
        regular = tr & z["pre"]
        mu = z["prior"][regular].mean(0)
        sd = z["prior"][regular].std(0).clip(0.05)
        x = intercept(((z["prior"][regular] - mu) / sd).clip(-5, 5))
        coef = fit(x, d.win.to_numpy(float)[regular], 100)
        offset = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ coef) * z["side"]
        x = intercept(design(z["info"], a))
        logit = offset + x @ fit(x[a], y[a], 300, offset[a])
        p = expit(logit)
        np.testing.assert_allclose(p[b], base[b], atol=1.0e-8)
        design0 = np.c_[x, offset]
        prob = p[a]
        weight = prob * (1 - prob)
        u = design0[a]
        ridge = np.eye(u.shape[1]) * 25
        ridge[0, 0] = 0
        coef = np.linalg.solve(u.T @ (weight[:, None] * u) + ridge, u.T @ (weight * true[a]))
        projection = (design0 @ coef) * ok
        slope = fit(np.c_[x[a], change(true)[a]], y[a], 300, offset[a])
        price = offset + x @ slope[:-4]
        conditional = np.column_stack([price + change(np.full(len(x), v)) @ slope[-4:] for v in STATES])
        # Closed clocks have no remaining casualties and are never used in training.
        # Keep the precomputed Salal reference for those rows at scoring time.
        records.append(np.c_[logit, projection, conditional].astype("f"))
    out = np.stack(records)
    assert out.shape[:2] == masks[0].shape
    value = out[masks[1]][np.argsort(np.where(masks[1])[1])]
    print(s, len(out), ((value[:, 1] - true) ** 2).mean(), flush=True)
    if s == "strict" and not clean:
        assert abs(((value[:, 1] - true) ** 2).mean() - 0.546726124) < 1.0e-6
    return out


def main():
    z = setup()
    fields = dict(e=z["t"]["e"], info=z["info"].astype("f"))
    for s in SPLITS:
        fields[s] = build(z, s)
    if PRIOR.exists():
        with np.load(PRIOR) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(PRIOR, **fields)


if __name__ == "__main__":
    main()
