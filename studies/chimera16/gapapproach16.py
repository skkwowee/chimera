"""First quiet development frames. Can stationary CTs cover approaching Ts?

pathgrid16 caches eye-to-torso rays for 0.5, 1 and 1.5 s projections of
the preceding half-second displacement, frozen at static obstructions.
Keep CT eyes fixed. Project T movement straight or straight and +/-45
degrees. Reverse the same motions as a control. A new line requires all
four current CT-to-T rays blocked. Facing uses half-second-old angles to
current positions, before any projection. These are spectator geometry
tests. No statement about seeing, hearing or choosing a route is implied.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from firstrike16 import I, J
from gaprefit16 import design
from history16 import OUT, development, folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def coverage(r, history):
    pose = history[r, -1].copy()
    pose[:, :, 3:5] = history[r, -2, :, 3:5]
    live = pose[:, :, 5] > 0
    valid = live[:, 5:, None] & live[:, None, :5]
    lag = degrees(pose)
    facing = lag[:, 5:, :5] <= 15
    dist = np.linalg.norm(pose[:, 5:, None, :3] - pose[:, None, :5, :3], axis=3)
    aim = np.exp(-lag / 15)
    weight = np.exp(-dist / 800) * (aim[:, 5:, :5] + aim[:, :5, 5:].transpose(0, 2, 1))

    def concentration(mask):
        mass = (weight * mask).astype(float)
        mass /= mass.sum((1, 2), keepdims=True).clip(min=1e-50)
        signal = (mass.sum(1) ** 2).sum(1) - (mass.sum(2) ** 2).sum(1)
        return np.where(mask.any((1, 2)), signal - 1 / live[:, :5].sum(1) + 1 / live[:, 5:].sum(1), 0)

    np.testing.assert_array_equal(I[25:], np.repeat(np.arange(5, 10), 5))
    np.testing.assert_array_equal(J[25:], np.tile(np.arange(5), 5))
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[r, 25:, :, :, 0, :]
    grid = grid.reshape(len(r), 5, 5, 2, 3, 4)
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1, 5:, :5]
    np.testing.assert_array_equal(grid[..., 0], np.broadcast_to(rays[..., 0, None, None], grid.shape[:-1]))
    now = rays.any(-1)
    assert (now <= valid).all()
    masks = dict(lag1=valid, facing=valid & facing, current=now)
    for k, direction in enumerate(("forward", "reverse")):
        paths = grid[..., k, :, 1:].any(-2)
        direct = paths[..., 0] & ~now
        fan = paths.any(-1) & ~now
        assert (direct <= fan).all() and (fan <= valid).all()
        masks[direction + "_straight"] = direct
        masks[direction] = fan
        masks[direction + "_facing"] = fan & facing
    masks["outside"] = valid & ~(now | masks["forward"])
    # Count distinct defenders, so seeing multiple hypothetical endpoints
    # or multiple Ts never gives one defender extra weight.
    counts = {k: mask.any(2).sum(1) for k, mask in masks.items()}
    current = np.c_[concentration(valid), counts["facing"], counts["current"]]
    features = dict(lag1=current[:, :1], facing=current[:, :2], current=current)
    for name in ("forward_straight", "reverse_straight", "forward", "reverse"):
        features[name] = np.c_[current, counts[name]]
    for name in ("forward", "reverse"):
        features[name + "_facing"] = np.c_[features[name], counts[name + "_facing"]]
    features["outside"] = concentration(masks["outside"])[:, None]
    # All ten at full health, no fire in two seconds, no potential cross-team
    # sight at nine samples spanning four seconds. Prior contact is possible.
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r].any((1, 2))
    seen = np.load(OUT / "pastview-local.npz")["possible"][r]
    visual = seen[:, :, 5:, :5].any((1, 2, 3)) | seen[:, :, :5, 5:].any((1, 2, 3))
    clean = (pose[:, :, 5] == 100).all(1) & ~fire & ~visual
    return features, masks, clean


def main():
    d, n, r, rd, age, state, bank = design()
    first = age == 0
    r, state = r[first], state[first]
    assert len(r) == np.unique(rd[first]).size
    x, masks, clean = coverage(r, development()[1])
    np.testing.assert_allclose(x["lag1"][:, 0], bank["lag1"][first])
    test = r < n
    y = d.win.to_numpy()[r]
    # Future firearm damage is used only to describe the selected pairs.
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    hit = (gun > 0) & (gun <= 192)
    outgoing, incoming = hit[:, 5:, :5], hit[:, :5, 5:].transpose(0, 2, 1)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
        np.testing.assert_array_equal(ref["r"], r[test])
        pred = {k: np.full(len(r), np.nan) for k in x}
        for _, _, tr, te in folds(d, split == "maps"):
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[check]])
            for k, block in x.items():
                z = np.c_[state, block]
                sc = StandardScaler().fit(z[train])
                model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(z[train]), y[train])
                assert model.n_iter_.max() < 500 and np.isnan(pred[k][check]).all()
                pred[k][check] = model.predict_proba(sc.transform(z[check]))[:, 1]
        np.testing.assert_allclose(pred["lag1"][test], ref["lag1"], atol=1e-6)
        for scope, use in (("all", test), ("clean", test & clean)):
            group = pd.factorize(d.series.iloc[r[use]])[0]
            m = group.max() + 1
            w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
            den = w @ np.bincount(group)
            for k, p in pred.items():
                assert np.array_equal(np.isfinite(p), test)
                mask = masks[k][use]
                err = (p[use] - y[use]) ** 2
                ctrl = "lag1" if k in ("lag1", "facing", "current", "outside") else "current"
                diff = (pred[ctrl][use] - y[use]) ** 2 - err
                low, high = np.quantile((w @ np.bincount(group, diff)) / den, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=k,
                        ref=ctrl,
                        rounds=use.sum(),
                        active=mask.any((1, 2)).sum(),
                        defenders=mask.any(2).sum(),
                        pairs=mask.sum(),
                        either_hits_3s=(mask & (outgoing[use] | incoming[use])).sum(),
                        ct_hits_3s=(mask & outgoing[use]).sum(),
                        t_hits_3s=(mask & incoming[use]).sum(),
                        brier=err.mean(),
                        gain=diff.mean(),
                        low=low,
                        high=high,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapapproach.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
