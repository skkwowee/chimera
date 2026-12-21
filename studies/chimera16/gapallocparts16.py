"""What changes when likely participants receive more weight?

Refit the conditional first-damage model. Break down its log odds into
additive blocks before averaging over pairs. Compare likely matchups with
uniform weighting, reversed motion, or independent player marginals.
Intercept, phase and team sizes cancel because the weights sum to one.

Apply a fixed 0.08 conversion to round log odds, the derivative at even
odds of gapallocation16's 0.16*tanh(L/2). No round fitting or tuning.
These are model components, not independent causal contributions.
"""

import numpy as np
import pandas as pd
from gapallocation16 import pairing
from gaplift16 import references
from gappairside16 import directional, pairs
from gapreadyfirst16 import readiness
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BLOCKS = {
    "resources": [0, 1, 2],
    "movement": [3, 4, 5, 6, 7],
    "facing": [8, 9, 10, 11],
    "state": [12, 13],
    "vision": [14, 15, 16, 17, 18, 22],
    "shots_hp": [19, 20, 21],
    "steps": list(range(23, 27)),
    "path": list(range(27, 35)),
    "item": list(range(35, 45)),
    "switch": list(range(45, 51)),
}


def contributions(d, n, r, x, tick, split):
    assert sorted(c for part in BLOCKS.values() for c in part) == list(range(x.shape[1]))
    n_pairs = (r < n).sum()
    result = np.full((n_pairs, len(BLOCKS)), np.nan)
    assert n_pairs == 201238 and np.array_equal(r < n, np.arange(len(r)) < n_pairs)
    a, b = tick.T
    with np.load(OUT / f"gapreadyfirst-{split}-local.npz") as z:
        check = z["history"]
    for _, name, tr, te in folds(d, split == "maps"):
        fit = np.isin(r, tr) & (a != b)
        test = np.flatnonzero(np.isin(r, te))
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        assert np.isnan(result[test]).all()
        norm = StandardScaler().fit(x[fit])
        m = LogisticRegression(C=0.03, max_iter=400).fit(norm.transform(x[fit]), a[fit] < b[fit])
        assert m.n_iter_.max() < 400
        terms = norm.transform(x[test]) * m.coef_
        result[test] = np.column_stack([terms[:, v].sum(1) for v in BLOCKS.values()])
        np.testing.assert_allclose(expit(result[test].sum(1) + m.intercept_[0]), check[test], atol=1e-7)
    assert np.isfinite(result).all()
    return result


def alternative_weights(r, i, j, opt):
    """Cycle the exposure weights among living teammates, leaving solos in place."""
    key = 25 * r + 5 * i + j

    def shift(k):
        present = np.bincount(5 * r + k, minlength=5 * (r.max() + 1)).reshape(-1, 5) > 0
        new = k.copy()
        for a in range(4, 0, -1):
            u = (k + a) % 5
            ok = present[r, u]
            new[ok] = u[ok]
        return new

    t, c = shift(i), shift(j)
    other = {"independent": opt["independent"], "backward": opt["backward"]}
    for name, u, v in [("rotate_t", t, j), ("rotate_ct", i, c), ("rotate_both", t, c)]:
        perm = 25 * r + 5 * u + v
        np.testing.assert_array_equal(np.sort(perm), key)
        other[name] = opt["matched"][np.searchsorted(key, perm)]
    return other


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    r, i, j, tick = pairs(h, n)
    x = np.c_[directional(h, r, i, j)["forward"], readiness(h, r, i, j)["history"]]
    y = dev.win.to_numpy()
    w = weights(dev)
    sid = pd.factorize(dev.series)[0]
    rows = []
    for split in ["teams", "maps"]:
        z, u, v, _, opt = pairing(split)
        for src, dst in zip([r, i, j], [z, u, v + 5], strict=True):
            np.testing.assert_array_equal(src[r < n], dst)
        blocks = contributions(d, n, r, x, tick, split)
        refs = references(split, y, w)
        # Local per-pair components allow earlier snapshots to be matched by player.
        np.savez_compressed(
            OUT / f"gapallocpair-{split}-local.npz", r=z, i=u, j=v + 5, **dict(zip(BLOCKS, blocks.T, strict=True))
        )
        # Reweight the same conditional model for the round-level controls.
        selected = sum(
            blocks[:, k] for k, name in enumerate(BLOCKS) if name not in ("resources", "state", "item", "switch")
        )
        variants = {
            name: np.bincount(z, (weight - opt["uniform"]) * selected)
            for name, weight in alternative_weights(z, u, v, opt).items()
        }
        np.savez_compressed(OUT / f"gapallocparts-{split}-alternatives-local.npz", **variants)
        for control in ["uniform", "independent", "backward"]:
            contrast = opt["matched"] - opt[control]
            shifts = {k: np.bincount(z, contrast * a) for k, a in zip(BLOCKS, blocks.T, strict=True)}
            np.testing.assert_allclose(shifts.pop("state"), 0, atol=1e-12)
            if control == "independent":
                for k in ("resources", "shots_hp", "item", "switch"):
                    # Single-player differences cancel up to float32 scaling.
                    np.testing.assert_allclose(shifts[k], 0, atol=1e-7)
                    shifts[k].fill(0)
            shifts["all"] = sum(shifts.values())
            shifts["kit"] = shifts["resources"] + shifts["item"] + shifts["switch"]
            shifts["position"] = shifts["movement"] + shifts["facing"] + shifts["path"]
            shifts["cues"] = shifts["vision"] + shifts["steps"] + shifts["shots_hp"]
            np.testing.assert_allclose(shifts["kit"] + shifts["position"] + shifts["cues"], shifts["all"], atol=1e-12)
            np.savez_compressed(OUT / f"gapallocparts-{split}-{control}-local.npz", **shifts)
            for base, p in refs.items():
                before = (p - y) ** 2
                full = (expit(logit(p) + 0.08 * shifts["all"]) - y) ** 2
                for model, s in shifts.items():
                    if abs(s).max() < 1e-12:
                        continue
                    after = expit(logit(p) + 0.08 * s)
                    loss = (after - y) ** 2
                    excluded = (expit(logit(p) + 0.08 * (shifts["all"] - s)) - y) ** 2
                    vs = interval(dev, w, excluded - full)
                    gain = before - loss
                    keep = ~np.isin(sid, np.argsort(np.bincount(sid, w * gain))[-2:])
                    rows.append(
                        dict(
                            split=split,
                            base=base,
                            control=control,
                            model=model,
                            brier=w @ loss,
                            abs_shift=w @ abs(after - p),
                            **interval(dev, w, gain),
                            omit_best_two=w[keep] @ gain[keep] / w[keep].sum(),
                            added=vs["gain"],
                            low=vs["lower"],
                            high=vs["upper"],
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapallocparts.csv", index=False)
    print(out.query("base=='candidate' and control=='uniform'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
