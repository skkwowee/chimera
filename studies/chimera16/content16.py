"""Allocate Brier changes over all four-group earlier-profile substitutions."""

from itertools import permutations
from math import comb

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights

GROUPS = ("motion", "turn", "routes", "events")


def allocate(values):
    assert values.shape[0] == 16
    phi = np.zeros((4, values.shape[1]))
    for order in permutations(range(4)):
        mask = 0
        for i in order:
            end = mask | (1 << i)
            phi[i] += (values[end] - values[mask]) / 24
            mask = end
    for i in range(4):
        exact = sum(
            (values[m | (1 << i)] - values[m]) / (4 * comb(3, m.bit_count())) for m in range(16) if not m & (1 << i)
        )
        np.testing.assert_allclose(exact, phi[i], atol=1e-12)
    np.testing.assert_allclose(phi.sum(0), values[-1] - values[0], atol=1e-12)
    return phi


def sign_test(dev, w, phi):
    # Exact sign flips are a sensitivity analysis conditional on exchangeable series signs.
    series = np.stack([np.bincount(pd.factorize(dev.series)[0], weights=w * row) for row in phi])
    assert series.shape == (4, 16)
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    norm = np.linalg.norm(series, axis=1).clip(min=1e-12)
    observed = abs(series.sum(1)) / norm
    simulated = abs(signs @ series.T) / norm
    np.testing.assert_allclose(simulated[0], observed, atol=1e-10)
    raw = (simulated >= observed - 1e-10).mean(0)
    adjusted = (simulated.max(1, keepdims=True) >= observed - 1e-10).mean(0)
    assert (adjusted >= raw).all()
    return raw, adjusted


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    _, g = windows(dev, h)
    quiet = dev[g["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    nohistory = dev["round"].isin([1, 13]) | (dev["round"] > 24)
    rows = []
    contributions = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        z = np.load(OUT / f"content-{split}.npz")
        raw = z["probe"].astype(float)
        assert raw.shape == (32, 6, len(dev)) and 0 <= raw.min() <= raw.max() <= 1
        np.testing.assert_allclose(z["winner"], np.load(OUT / f"habitcheck-{split}.npz")["winner"], atol=1e-5)
        for k in (0, 16):
            np.testing.assert_allclose(z["winner"], raw[k], atol=1e-6)
        np.testing.assert_allclose(
            raw[:, :, nohistory], np.broadcast_to(raw[:1, :, nohistory], raw[:, :, nohistory].shape), atol=1e-6
        )
        p = {"base": base}
        pairs = []
        for bank, ix in [("original", slice(3)), ("fresh", slice(3, 6)), ("pooled", slice(None))]:
            q = raw[:, ix].mean(1)
            both = (q[:16] + q[16:]) / 2
            aligned = bank + "_aligned"
            p[aligned] = both[0]
            for tag, v in [("forward", q[15]), ("reverse", q[31]), ("both", both[15])]:
                name = bank + "_" + tag
                p[name] = v
                pairs.append((name, aligned))
            adj = bank + "_adjusted"
            correction = np.clip(base + 0.5 * (both[:1] - both), 0, 1)
            p[adj] = correction[15]
            pairs.append(("base", adj))
            for label, values, sign in [("model", both, 1), ("transfer", correction, -1)]:
                # Positive terms mean aligned content helps, or transferring the contrast helps.
                loss = (values - dev.win.to_numpy()) ** 2
                phi = allocate(sign * loss)
                w = weights(dev)
                raw_p, family_p = sign_test(dev, w, phi)
                for i, key in enumerate(GROUPS):
                    contributions.append(
                        dict(
                            split=split,
                            bank=bank,
                            metric=label,
                            group=key,
                            sign_p=raw_p[i],
                            family_p=family_p[i],
                            total=sign * w @ (loss[-1] - loss[0]),
                            **interval(dev, w, phi[i]),
                        )
                    )
        np.savez(OUT / f"content-{split}-local.npz", **p)
        for sample, f in dict(
            all=dev, quiet=quiet, first=first, stable=dev[g["stable"]], changed=dev[g["changed"]]
        ).items():
            idx = f.index.to_numpy()
            w = weights(f) if sample != "quiet" else np.full(len(f), 1 / len(f))
            y = f.win.to_numpy()
            for a, b in pairs:
                old = (p[a][idx] - y) ** 2
                new = (p[b][idx] - y) ** 2
                stats = score(p[b][idx], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(idx),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(f, w, old - new),
                    )
                )
    t = pd.DataFrame(rows)
    c = pd.DataFrame(contributions)
    assert len(t) == 120 and len(c) == 48
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-9)
    grouped = c.groupby(["split", "bank", "metric"])
    np.testing.assert_allclose(grouped.gain.sum(), grouped.total.first(), atol=1e-10)
    t.to_csv(OUT / "content.csv", index=False)
    c.to_csv(OUT / "allocation.csv", index=False)
    print(t[(t["sample"] == "all") & t.recipe.str.startswith("pooled")].round(7).to_string(index=False))
    print(c[c.bank == "pooled"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
