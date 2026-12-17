"""Explain the marginal-preserving interaction adjustment, with local anonymous replay slots."""

import argparse

import numpy as np
import pandas as pd
from convert16 import product
from firstrike16 import I, J
from history16 import OUT, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def center(q, v):
    total = q.sum((2, 3), keepdims=True).clip(min=1e-30)
    rows = q.sum(3, keepdims=True) / total
    cols = q.sum(2, keepdims=True) / total
    temp = v - (v * cols).sum(3, keepdims=True)
    return temp - (temp * rows).sum(2, keepdims=True)


def trace(split, window):
    q = np.load(OUT / f"firstrike-{split}-local.npz")["direct"][:, :-1]
    p = product(q)
    z = np.load(OUT / f"conversion-{split}-local.npz")["social"]
    raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
    effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
    v = z[..., 1] * effect[:, J] + z[..., 2] * effect[:, I]
    joint = q.reshape(-1, 2, 5, 5)
    val = v.reshape(joint.shape)
    centered = center(joint, val)
    rng = np.random.default_rng(16)
    shifted = val + rng.normal(size=val.shape[:3] + (1,)) + rng.normal(size=val.shape[:2] + (1, 5))
    np.testing.assert_allclose(center(joint, shifted), centered, atol=1e-12)
    np.testing.assert_allclose(
        center(joint[:, :, ::-1, ::-1], val[:, :, ::-1, ::-1]), centered[:, :, ::-1, ::-1], atol=1e-12
    )
    terms = (q - p) * centered.reshape(q.shape)
    delta = terms.sum(1)
    np.testing.assert_allclose(delta, ((q - p) * v).sum(1), atol=1e-12)
    pred = np.load(OUT / f"convert-{split}-local.npz")
    base = pred["timing"]
    final = pred["social_only"]
    clip = np.clip(base + delta, 0, 1) - (base + delta)
    np.testing.assert_allclose(base + delta + clip, final, atol=1e-12, rtol=0)
    if window is not None:
        k = window
        if not 0 <= k < len(q):
            raise ValueError("Choose a development window from 0 to " + str(len(q) - 1))
        print(split, "T win before, after, clipping adjustment", base[k], final[k], clip[k])
        for e in np.argsort(-abs(terms[k]))[:5]:
            print(
                f"Slot {I[e]} to {J[e]} first hit {q[k, e]:.2%} vs independent {p[k, e]:.2%}, "
                f"T win contribution {100 * terms[k, e]:+.5f} pp"
            )
        print("Remaining pairs in pp", 100 * (delta[k] - terms[k, np.argsort(-abs(terms[k]))[:5]].sum()))
    return terms, base, final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int)
    args = parser.parse_args()
    dev, _, _ = load_forecasts()
    rows = []
    tops = []
    for split in ("teams", "maps"):
        terms, base, final = trace(split, args.window)
        diff = abs(final - base)
        tops.append((diff, abs(terms).argmax(1)))
        error = (base - dev.win.to_numpy()) ** 2 - (final - dev.win.to_numpy()) ** 2
        w = weights(dev)
        for threshold in (1, 0.01, 0.002):
            mask = diff <= threshold
            subset = dev[mask]
            rows.append(
                dict(
                    split=split,
                    threshold=threshold,
                    excluded=int((~mask).sum()),
                    share_removed=(w[~mask] @ error[~mask]) / (w @ error),
                    **interval(subset, weights(subset), error[mask]),
                )
            )
    (a, i), (b, j) = tops
    active = (a > 0.002) & (b > 0.002)
    print("Shared large shifts and matching top pairs", active.sum(), (i[active] == j[active]).sum())
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "explainpair.csv", index=False)


if __name__ == "__main__":
    main()
