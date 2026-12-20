"""Separate extrapolated observer and opponent positions in quiet snapshots.
Each variant projects one endpoint per directed ray, on both teams.
These are geometric ablations, not interventions on individual players.
"""

import numpy as np
import pandas as pd
from gaprace16 import design, fit
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from projectray16 import project


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    r = design(h)[0]
    rays, parts = project(d.iloc[r], h[r], separate=True)
    assert np.array_equal(rays, np.load(OUT / "projectray-local.npy", mmap_mode="r")[r])
    np.save(OUT / "gaprole-local.npy", parts)
    ix, models, tick = design(h, parts)
    assert np.array_equal(ix, r)
    y = tick < tick[:, ::-1]
    valid = r < n
    scored = r[valid]
    result = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r) * 2, np.nan) for k in ("eye", "torso", "reverse_eye", "reverse_torso")}
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            a, b = np.isin(r, tr).repeat(2), np.isin(r, te).repeat(2)
            if b.any():
                for key, p in pred.items():
                    assert np.isnan(p[b]).all()
                    p[b] = fit(models[key], y.ravel(), a, b)
        cache = np.load(OUT / f"gaprace-{split}-local.npz")
        assert np.array_equal(cache["r"], scored)
        scores = {k: v.reshape(-1, 2)[valid] for k, v in pred.items()}
        np.savez(OUT / f"gaprole-{split}-local.npz", r=scored, **scores)
        scores.update({k: cache[k] for k in ("state", "forward", "reverse")})
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        shifts = {}
        for key, p in scores.items():
            assert np.isfinite(p).all()
            delta = p - scores["state"]
            z = ref.copy()
            z[scored] = (ref[scored] + 0.1 * (delta[:, 0] - delta[:, 1])).clip(0, 1)
            shifts[key] = z
        for key, control in [(k, "state") for k in scores if k != "state"] + [
            ("eye", "reverse_eye"),
            ("torso", "reverse_torso"),
            ("torso", "eye"),
            ("forward", "torso"),
            ("forward", "eye"),
        ]:
            gain = ((scores[control] - y[valid]) ** 2 - (scores[key] - y[valid]) ** 2).mean(1)
            by = pd.Series(gain).groupby(dev.series.to_numpy()[scored]).agg(["sum", "size"])
            draw = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
            lo, hi = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
            win = dev.win.to_numpy()
            change = (shifts[control] - win) ** 2 - (shifts[key] - win) ** 2
            result.append(
                dict(
                    split=split,
                    model=key,
                    control=control,
                    damage=gain.mean(),
                    damage_low=lo,
                    damage_high=hi,
                    **interval(dev, w, change),
                )
            )
    out = pd.DataFrame(result)
    out.to_csv(OUT / "gaprole.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
