"""Predict who will occupy an active player's former location from the observed prefix."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from quietgate15 import gate
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights
from transitions15 import targets


def design(h):
    # Only full rosters enter this feature builder.
    assert (h[..., 5] > 0).all()
    pos = h[..., :3] / 1000
    now = pos[:, -1]
    side = np.arange(10) // 5
    same = side[:, None] == side
    diff = now[:, None] - now[:, :, None]
    dist = np.linalg.norm(diff, axis=-1)
    static = [np.broadcast_to(side, dist.shape[:2]), h[:, -1, :, 5] / 100]
    movement = []
    for mask in (same & ~np.eye(10, dtype=bool), ~same):
        nearest = np.where(mask, dist, np.inf).min(2)
        proximity = np.exp(-dist / 0.4) * mask
        static.extend([nearest, np.exp(-nearest / 0.4), proximity.sum(2)])
        for lag in (2, 8):
            step = now - pos[:, -1 - lag]
            own = np.linalg.norm(step, axis=-1)
            approach = -(step[:, None] * diff).sum(3) / dist.clip(min=0.01)
            toward = np.where(mask, approach / (1 + dist), -np.inf).max(2)
            movement.extend([toward, (proximity * approach).sum(2), own * proximity.sum(2)])
    movement.extend(np.linalg.norm(now - pos[:, -1 - k], axis=-1) for k in (2, 8))
    return np.stack(static, axis=2), np.stack(movement, axis=2)


def labels(now, future):
    side = np.arange(10) // 5
    same = side[:, None] == side
    offset = future[:, None, :, :3] - now[:, :, None, :3]
    near = (np.linalg.norm(offset, axis=-1) < 400) & (future[:, None, :, 5] > 0)
    left = (np.linalg.norm(now[..., :3] - future[..., :3], axis=-1) >= 400) & (future[..., 5] > 0)
    far = np.linalg.norm(now[:, None, :, :3] - now[:, :, None, :3], axis=-1) >= 400
    return np.stack([left & (near & group).any(2) for group in (same, ~same, same & far)], 2)


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    _, idx = targets(d, h, r)
    flags = np.load(DEST / "observed_local.npy", mmap_mode="r")
    keep = gate(h, flags) & (idx >= 0)
    ix = np.flatnonzero(keep)
    static, movement = design(h[ix])
    y = labels(h[ix, -1], h[idx[ix], -1])
    order = [1, 2, 3, 4, 0, 6, 7, 8, 9, 5]
    for z, shuffled in zip((static, movement), design(h[ix[:100]][:, :, order])):
        np.testing.assert_allclose(z[:100, order], shuffled, atol=1e-5)
    assert not labels(h[ix, -1], h[ix, -1]).any()
    own = [2, 5, 8, 11, 12, 13]
    group = [0, 1, 3, 4, 6, 7, 9, 10]
    shifted = movement.copy()
    shifted[..., group] = movement[:, order][:, :, group]
    rows = []
    for split in ("teams", "maps"):
        folds = []
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr if name is None else tr[~same[tr]]
                test = te if name is None else te[same[te]]
                a, b = np.flatnonzero(np.isin(ix, train)), np.flatnonzero(np.isin(ix, test))
                assert np.isin(idx[ix[a]], train).all()
                if len(b):
                    folds.append((a, b))
        sub = dev.iloc[ix[ix < len(dev)]]
        n = len(sub)
        w = weights(sub)
        for k, key in enumerate(("teammate", "opponent", "arrival")):
            losses = {}
            for mode, x in (
                ("static", static),
                ("own", np.dstack([static, movement[..., own]])),
                ("shift_group", np.dstack([static, shifted])),
                ("peer", np.dstack([static, movement[:, order]])),
                ("aligned", np.dstack([static, movement])),
            ):
                p = np.full((n, 10), np.nan)
                for train, test in folds:
                    z = x[train].reshape(-1, x.shape[-1])
                    mu, sd = z.mean(0), z.std(0).clip(min=1e-4)
                    wt = round_weights(d.iloc[ix[train]]).repeat(10)
                    fit = LogisticRegression(C=0.005, max_iter=300).fit(
                        ((z - mu) / sd).clip(-6, 6), y[train, :, k].ravel(), sample_weight=wt / wt.mean()
                    )
                    v = x[test].reshape(-1, x.shape[-1])
                    p[test] = fit.predict_proba(((v - mu) / sd).clip(-6, 6))[:, 1].reshape(-1, 10)
                assert np.isfinite(p).all()
                losses[mode] = ((p - y[:n, :, k]) ** 2).mean(1)
            for mode in ("static", "own", "shift_group", "peer"):
                ref, new = losses[mode], losses["aligned"]
                by = pd.Series(w * (ref - new)).groupby(sub["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        target=key,
                        control=mode,
                        windows=n,
                        positive=y[:n, :, k].sum(),
                        reference=w @ ref,
                        brier=w @ new,
                        maps=(by > 0).sum(),
                        **interval(sub, w, ref - new),
                    )
                )
            print(split, key, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "inherit.csv", index=False)


if __name__ == "__main__":
    main()
