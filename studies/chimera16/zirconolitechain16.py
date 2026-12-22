"""Zirconolite. Separate the chance to fire from the chance to convert.

Primary: any qualifying helper damage on the shooter for exact quiet
candidates at +38. Use all available living non-victim allies in
training, both +32 and +38. Fit by fold from sufficient statistics.
Predict early and late first shots separately and fit conditional
damage, damage with survival and surviving trade for each branch.
Forecast a mixture, never selecting a held branch with actual fire.
A no-shot branch has no hits in this development bank. Fit alternate
direct and single-fire models. Compare pooling to personal hearing
estimates at matching width. Reports are simulated.
"""

import numpy as np
from zirconolitebank16 import CACHE, load
from zirconolitegear16 import SPLITS, actors

MAIN = ("joint", "own", "vanilla", "update")
TEST = ("rotate", "wrong", "prior", "body", "reverse", "fixed", "quiet", "noscreen", "step", "lag")


def path(s, k):
    return CACHE / f"zirconolitechain-{s}-{k}-local.npz"


def sample(z):
    live = z["live"] & (np.arange(5) != z["v"][:, None] % 5)
    i, j = np.where(live)
    fire = z["shot"][i, j] <= 128
    early = z["shot"][i, j] <= 64
    hit = z["hit"][i, j] <= 128
    safe = hit & (z["lost"][i, j] > 128)
    trade = z["trade"][i, j]
    assert not ((hit | trade) & ~fire).any()
    return i, j, np.c_[early, fire & ~early, hit, safe, trade].astype(float)


def folds(z):
    tr = np.concatenate([z["train_" + s] for s in SPLITS], 0)
    groups, ix = np.unique(tr.T, axis=0, return_inverse=True)
    return groups, ix.ravel()


def normal(mat, n):
    # Ridge penalty in the standardized coordinate system.
    a = mat[:n, :n].copy()
    u = a[0] / a[0, 0]
    v = (np.diag(a) / a[0, 0] - u * u).clip(0.0025)
    v[0] = 0
    a[np.diag_indices(n)] += v * (a[0, 0] * 0.08 + 32)
    return np.linalg.solve(a, mat[:n, n:])


def fit(z, x, y, i, groups, ix, splits):
    x = np.c_[np.ones(len(x)), x]
    n = x.shape[1]
    xy = np.c_[x, y]
    bucket = ix[i]
    grams = []
    for g in range(len(groups)):
        f = xy[bucket == g]
        h = f[f[:, n] > 0]
        l = f[f[:, n + 1] > 0]
        grams.append([f.T @ f, h.T @ h, l.T @ l])
    grams = np.stack(grams)
    for s in splits:
        out = np.full((len(i), 12), np.nan)
        for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
            mask = te[i]
            k = np.unique(ix[tr])
            assert (np.isin(ix, k) == tr).all()
            m, a, b = grams[k].sum(0)
            w = x[mask]
            p = (w @ normal(m, n)).clip(0, 1)
            pa = (w @ normal(a, n)[:, 2:]).clip(0, 1)
            pb = (w @ normal(b, n)[:, 2:]).clip(0, 1)
            pc = (w @ normal(a + b, n)[:, 2:]).clip(0, 1)
            # Exclusive shot branches with a residual no-shot mass.
            u = p[:, :2] / p[:, :2].sum(1, keepdims=True).clip(1)
            q = u[:, :1] * pa + u[:, 1:] * pb
            out[mask] = np.c_[p[:, 2:], q, u.sum(1, keepdims=True) * pc, u, u.sum(1)]
        assert np.isfinite(out).all()
        yield s, out


def main():
    z = load()
    i, j, y = sample(z)
    groups, ix = folds(z)
    for key in MAIN + TEST:
        x = actors(z, key)[i, j]
        for s, p in fit(z, x, y, i, groups, ix, SPLITS if key in MAIN else ("strict",)):
            file = path(s, key)
            if file.exists():
                with np.load(file) as f:
                    np.testing.assert_array_equal(p, f["pred"])
            else:
                np.savez(file, i=i, j=j, pred=p)
        print(key, flush=True)


if __name__ == "__main__":
    main()
