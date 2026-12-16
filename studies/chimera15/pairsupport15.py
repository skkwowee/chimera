"""Cross-fit forecasts of support at each occupied position, then test round winners."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from pairfuture15 import labels
from pairtrees15 import design
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingClassifier
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def summarize(live, i, a, b, value):
    # Sum the proximity mass from either side around each focal position.
    same = a // 5 == b // 5
    code = (i * 10 + a) * 2 + same
    v = np.bincount(code, weights=value, minlength=live.size * 2).reshape(-1, 10, 2)
    v = np.concatenate([v, v[:, :, 1:] - v[:, :, :1]], 2)
    v = v.reshape(-1, 2, 5, 3)
    mask = live.reshape(-1, 2, 5, 1)
    mean = (v * mask).sum(2) / mask.sum(2)
    low = np.where(mask, v, np.inf).min(2)
    high = np.where(mask, v, -np.inf).max(2)
    result = np.column_stack(
        [mean.reshape(len(live), -1), low.reshape(len(live), -1), high.reshape(len(live), -1), mean[:, 0] - mean[:, 1]]
    )
    assert np.isfinite(result).all()
    return result.astype(np.float32)


def main():
    from features14 import development, make_blocks

    d, h, r, _ = development()
    dev, _, m = load_forecasts()
    prev, groups = windows(d, h)
    live = h[:, -1, :, 5] > 0
    valid = live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    i, a, b = np.nonzero(valid)
    t = labels(h, prev)[i, a, b]
    x, k = design(h, r, d, i, a, b)
    w = round_weights(d)
    y = d.win.to_numpy()
    series = pd.factorize(d.series)[0]
    forward = np.full(len(d), -1)
    forward[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    gap = x[:, 2]
    near = np.exp(-gap / 650)

    def pool(v):
        return summarize(live, i, a, b, v)

    blocks = make_blocks(d, h, r)
    base = np.column_stack([*blocks.values(), pool(near)])
    facing = pool(near * x[:, k + 5])
    extrapolate = pool(np.exp(-np.maximum(gap - x[:, 4], 0) / 650))
    direct = np.column_stack([base, facing, extrapolate])
    rows = []
    for split in ("teams", "maps"):
        out = {key: np.full(len(dev), np.nan) for key in ("base", "direct", "motion", "status", "both")}
        for fold in range(8):
            train, test = partition(d, fold)
            for name in [None] if split == "teams" else sorted(d.iloc[test]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                tr = train[~same[train]]
                te = test[same[test]] if name else test
                assert not np.isfinite(out["base"][te]).any()
                pred = np.zeros((len(i), 4), np.float32)
                rng = np.random.default_rng(1500 + fold)
                half = rng.permutation(series.max() + 1)[series] % 2
                for j in (0, 1):
                    fit = tr[half[tr] != j]
                    hold = np.r_[tr[half[tr] == j], te[half[te] == j]]
                    assert not np.intersect1d(series[fit], series[hold]).size
                    eligible = np.flatnonzero(np.isin(i, fit) & (t >= 0))
                    ix = rng.choice(eligible, min(len(eligible), 60000), replace=False)
                    assert np.isin(forward[i[ix]], fit).all()
                    wt = w[i[ix]] / np.bincount(i)[i[ix]]
                    model = HistGradientBoostingClassifier(
                        max_iter=35,
                        max_leaf_nodes=12,
                        min_samples_leaf=100,
                        l2_regularization=3,
                        early_stopping=False,
                        random_state=15,
                    )
                    model.fit(x[ix], t[ix], sample_weight=wt / wt.mean())
                    keep = np.isin(i, hold)
                    pred[keep] = model.predict_proba(x[keep])
                np.testing.assert_allclose(pred[np.isin(i, np.r_[tr, te])].sum(1), 1, atol=1e-6)
                # Approximate a move by 500 units. Condition movement on remaining active.
                p = pred[:, :3] / pred[:, :3].sum(1, keepdims=True).clip(min=1e-8)
                future = (
                    p[:, 0] * np.exp(-np.maximum(gap - 500, 0) / 650)
                    + p[:, 1] * near
                    + p[:, 2] * np.exp(-(gap + 500) / 650)
                )
                motion = pool(future - near)
                status = pool(near * pred[:, 3])
                for key, z in dict(
                    base=base,
                    direct=direct,
                    motion=np.column_stack([direct, motion]),
                    status=np.column_stack([direct, status]),
                    both=np.column_stack([direct, motion, status]),
                ).items():
                    model = HistGradientBoostingClassifier(
                        max_iter=95,
                        max_leaf_nodes=7,
                        min_samples_leaf=80,
                        l2_regularization=4,
                        early_stopping=False,
                        random_state=15,
                    )
                    model.fit(z[tr], y[tr], sample_weight=w[tr] / w[tr].mean())
                    out[key][te] = model.predict_proba(z[te])[:, 1]
                print(split, fold, name, flush=True)
        assert all(np.isfinite(v).all() for v in out.values())
        np.savez(DEST / f"pairsupport-local-{split}.npz", **out)
        if split == "teams":
            out["candidate"] = m["candidate"]["win"][:, 1].astype(float)
        for group, mask in dict(
            all=np.ones(len(dev), bool), quiet=groups["quiet"][: len(dev)], stable=groups["stable"][: len(dev)]
        ).items():
            frame = dev[mask]
            wt = weights(frame)
            pairs = [
                ("base", "direct"),
                ("direct", "motion"),
                ("direct", "status"),
                ("direct", "both"),
                ("status", "both"),
            ]
            if split == "teams":
                pairs.append(("candidate", "both"))
            for ctrl, key in pairs:
                old = (out[ctrl][mask] - frame.win.to_numpy()) ** 2
                new = (out[key][mask] - frame.win.to_numpy()) ** 2
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        control=ctrl,
                        recipe=key,
                        windows=len(frame),
                        reference=wt @ old,
                        brier=wt @ new,
                        **interval(frame, wt, old - new),
                    )
                )
        pd.DataFrame(rows).to_csv(DEST / "pairsupport.csv", index=False)


if __name__ == "__main__":
    main()
