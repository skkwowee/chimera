"""Quiet CT yaw toward a firing ally in the 251 early no-loss/no-sight windows.

Freeze both positions at the final 8 Hz sample strictly before the latest
living CT's last shot (lowest slot on ties). Positive change reduces absolute
yaw error. Compare equal-length intervals spanning the shot and immediately
before it, plus a preceding placebo interval. Require a strictly post-shot
endpoint by cutoff. A zero-age shot has no follow-up. Average helpers within
window, then average windows. Bootstrap whole series. These windows were
selected retrospectively at cutoff, and the last shot can continue a burst.
The measured turn does not establish hearing, a response, or a causal gain.
"""

import numpy as np
import pandas as pd
from formcontext16 import contexts
from formfire16 import groups
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    h = development()[1]
    active, axes = contexts(dev, h)
    r = np.flatnonzero(active & (axes["living_fire_05s"] == "CT"))
    r = r[groups(h, r, axes)["early_no_loss_no_sight"]]
    assert len(r) == 251
    with np.load(OUT / "fireclock-local.npz") as z:
        age = z["age"][r]
        shots = z["counts"][r, -2:]
    live = h[r, -1, :, 5] > 0
    firing = live & (age >= 0) & (age < 32)
    j = np.where(firing, age, 999).argmin(1)
    i = np.arange(len(r))
    lag = age[i, j]
    assert (j >= 5).all() and ((lag >= 0) & (lag < 32)).all()
    quiet = live & ~shots.any(1) & (h[r, -1, :, 5] == h[r, -3, :, 5])
    a, k = np.where(quiet & (np.arange(10) >= 5))
    assert len(np.unique(a)) == len(r)
    z = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    anchor = 15 - lag[a] // 8
    offset = (16 - anchor) * 8 - lag[a]
    assert ((offset >= 1) & (offset <= 8)).all()
    helper = z[r[a], anchor, k]
    ref = z[r[a], anchor, j[a]]
    delta = ref[:, :2] - helper[:, :2]
    bearing = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    dist = np.linalg.norm(delta, axis=1)
    yaw = z[r[a], :, k, 3]
    error = np.abs((yaw - bearing[:, None] + 180) % 360 - 180)
    row = np.arange(len(a))
    assert np.all(z[r[a], :, k, 5] > 0)
    frame = dev.iloc[r].reset_index(drop=True)
    rounds = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()

    def at(t):
        assert ((t >= 0) & (t <= 16)).all()
        return error[row, t]

    def falling(t):
        return at(anchor - t) - at(anchor)

    out = []
    for name, duration in [
        ("cutoff", 16 - anchor),
        ("250ms", np.full_like(a, 2)),
        ("375ms", np.full_like(a, 3)),
        ("500ms", np.full_like(a, 4)),
    ]:
        end = anchor + duration
        ok = (end <= 16) & (8 * duration > offset)
        prior = falling(duration)
        earlier = falling(2 * duration) - prior
        around = at(anchor) - at(end.clip(max=16))
        for scope, mask in dict(
            all=dist >= 0,
            near=dist <= 600,
            far=dist > 600,
            single_shot=shots.sum((1, 2))[a] == 1,
            nearest=dist == pd.Series(dist).groupby(a).transform("min").to_numpy(),
        ).items():
            use = ok & mask
            if not use.any():
                continue
            tab = (
                pd.DataFrame(
                    dict(
                        window=a[use],
                        before=prior[use],
                        around=around[use],
                        placebo=(prior - earlier)[use],
                        change=(around - prior)[use],
                        toward10=around[use] >= 10,
                        before10=prior[use] >= 10,
                        after_ticks=(duration * 8 - offset)[use],
                    )
                )
                .groupby("window")
                .mean()
            )
            ids = tab.index.to_numpy()
            winsor10 = tab.change.clip(-10, 10).mean()
            by = tab.change.groupby(frame.series).agg(["sum", "size"]).to_numpy()
            draws = np.random.default_rng(16).integers(0, len(by), size=(4000, len(by)))
            num, den = by[draws].sum(1).T
            lo, hi = np.quantile(num / den, [0.025, 0.975])
            out.append(
                dict(
                    endpoint=name,
                    scope=scope,
                    eligible=len(r),
                    zero_age=(lag == 0).sum(),
                    windows=len(ids),
                    clipped10=winsor10,
                    pairs=use.sum(),
                    rounds=np.unique(rounds[ids]).size,
                    series=len(by),
                    positive_series=(by[:, 0] > 0).sum(),
                    **tab.mean().to_dict(),
                    lower=lo,
                    upper=hi,
                )
            )
    table = pd.DataFrame(out)
    assert table.iloc[0].windows == (lag > 0).sum()
    table.to_csv(OUT / "formturn.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
