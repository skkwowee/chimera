"""Estimate four-class future motion from current distance and linear continuation bins."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from pairfuture15 import labels
from revision15 import windows
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def keys(h, i, a, b):
    src = h[i, -1, a, :3]
    dst = h[i, -1, b, :3]
    gap = np.linalg.norm(src - dst, axis=1)
    side = (a // 5) * 2 + b // 5
    distance = side * 8 + np.digitize(gap, [250, 500, 750, 1000, 1500, 2000, 3000])
    motion = []
    for duration in (1, 4):
        v = (dst - h[i, -1 - 2 * duration, b, :3]) / duration
        close = gap - np.linalg.norm(src - (dst + 5 * v), axis=1)
        motion.append(np.digitize(close, [-600, -250, -60, 60, 250, 600]))
    return [distance, distance * 7 + motion[0], distance * 49 + motion[0] * 7 + motion[1]]


def main(transfer, study="pairfuture"):
    from features14 import development

    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, groups = windows(d, h)
    lab = labels(h, prev)
    forward = np.full(len(d), -1, dtype=int)
    forward[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    i, a, b = np.nonzero(lab >= 0)
    t = lab[i, a, b]
    z = keys(h, i, a, b)
    w = round_weights(d)[i] / np.bincount(i)[i]
    dev_idx = np.flatnonzero(i < n)
    assert np.array_equal(dev_idx, np.arange(len(dev_idx)))
    pred = np.full((3, len(dev_idx), 4), np.nan)
    for f in range(8):
        tr, te = partition(d, f)
        for name in [None] if not transfer else sorted(d.iloc[te]["map"].unique()):
            same = d["map"].eq(name).to_numpy()
            train = np.flatnonzero(np.isin(i, tr[~same[tr]]))
            assert np.isin(forward[np.unique(i[train])], tr[~same[tr]]).all()
            test = np.flatnonzero(np.isin(i, te[same[te]] if name else te))
            wt = w[train] / w[train].mean()
            prior = np.bincount(t[train], weights=wt, minlength=4) / wt.sum()
            for k, bin_id in enumerate(z):
                count = np.bincount(bin_id[train] * 4 + t[train], weights=wt, minlength=4 * 32 * 49).reshape(-1, 4)
                freq = count[bin_id[test]]
                prior = (freq + 100 * prior) / (freq.sum(1, keepdims=True) + 100)
                pred[k, test] = prior
    np.testing.assert_allclose(pred.sum(2), 1, atol=1e-6)
    i, a, b, t = [v[dev_idx] for v in (i, a, b, t)]
    prefix = study + ("maps" if transfer else "")
    model = np.load(DEST / f"{prefix}-local-moving.npy")[i, a, b].astype(float)
    all_p = dict(distance=pred[0], one=pred[1], four=pred[2], model=model, blend=(model + pred[2]) / 2)
    mover = i * 10 + b
    status = np.bincount(mover, weights=model[:, 3])[mover] / np.bincount(mover)[mover]
    for key, v in [("velocity_status", pred[2]), ("blend_status", all_p["blend"]), ("scene_status", model)]:
        movement = v[:, :3] / v[:, :3].sum(1, keepdims=True)
        all_p[key] = np.c_[movement * (1 - status[:, None]), status]
        np.testing.assert_allclose(all_p[key].sum(1), 1, atol=1e-7)
    rows = []
    for target, limit in [("all", 4), ("active", 3)]:
        losses = {}
        for key, v in all_p.items():
            prob = v[:, :limit] / v[:, :limit].sum(1, keepdims=True)
            losses[key] = ((prob - np.eye(4)[t, :limit]) ** 2).sum(1)
        for side, select in [("team", a // 5 == b // 5), ("opponents", a // 5 != b // 5)]:
            keep = select & (t < limit)
            count = np.bincount(i[keep], minlength=n)
            scores = {
                k: np.bincount(i[keep], weights=v[keep], minlength=n) / count.clip(min=1) for k, v in losses.items()
            }
            for group, mask in [("all", count > 0), ("quiet", (count > 0) & groups["quiet"][:n])]:
                frame = dev[mask]
                wt = weights(frame)
                for ctrl, key in [
                    ("distance", "model"),
                    ("one", "model"),
                    ("four", "model"),
                    ("four", "blend"),
                    ("model", "blend"),
                    ("blend", "velocity_status"),
                    ("blend", "blend_status"),
                    ("model", "scene_status"),
                    ("four", "velocity_status"),
                ]:
                    if limit == 3 and key.endswith("_status"):
                        continue
                    old, new = scores[ctrl][mask], scores[key][mask]
                    rows.append(
                        dict(
                            target=target,
                            side=side,
                            group=group,
                            control=ctrl,
                            recipe=key,
                            windows=mask.sum(),
                            pairs=count[mask].sum(),
                            reference=wt @ old,
                            brier=wt @ new,
                            **interval(frame, wt, old - new),
                        )
                    )
    table = pd.DataFrame(rows)
    baseline = pd.read_csv(DEST / f"{prefix}_pairs.csv")
    np.testing.assert_allclose(
        table.query('target=="all" and control=="four" and recipe=="model"').brier,
        baseline[baseline.control == "static"].brier,
        atol=1e-7,
    )
    print(table[(table.group == "all") & (table.control == "four")].round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_prior.csv", index=False)


if __name__ == "__main__":
    main("--maps" in sys.argv)
