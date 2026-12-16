"""Compare per-pair movement with tree forecasts from simple kinematics and replay context."""

import argparse

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from pairfuture15 import labels
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingClassifier
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def design(h, r, d, i, a, b):
    current = h[i, -1, b, :3]
    anchor = h[i, -1, a, :3]
    gap = np.linalg.norm(anchor - current, axis=1)
    motion = [a // 5, b // 5, gap]
    for span in (1, 4):
        prev = h[i, -1 - 2 * span, b, :3]
        v = (current - prev) / span
        motion.extend(
            [
                np.linalg.norm(v, axis=1),
                gap - np.linalg.norm(anchor - current - 5 * v, axis=1),
                np.linalg.norm(anchor - prev, axis=1) - gap,
            ]
        )
    angle = np.deg2rad(h[i, -1, b, 3])
    facing = (
        (anchor[:, 0] - current[:, 0]) * np.cos(angle) + (anchor[:, 1] - current[:, 1]) * np.sin(angle)
    ) / gap.clip(min=1)
    live = (h[:, -1, :, 5] > 0).reshape(len(d), 2, 5).sum(-1)
    extra = [
        d.seconds.to_numpy()[i],
        h[i, -1, b, 5],
        h[i, -1, b, 13],
        live[i, 0],
        live[i, 1],
        facing,
        r[i, -1, b, 2],
        r[i, -1, a, 2],
    ]
    return np.column_stack(motion + extra).astype(np.float32), len(motion)


def main():
    from features14 import development

    parser = argparse.ArgumentParser()
    parser.add_argument("--ablate", action="store_true")
    ablate = parser.parse_args().ablate
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    prev, groups = windows(d, h)
    lab = labels(h, prev)
    i, a, b = np.nonzero(lab >= 0)
    t = lab[i, a, b]
    x, k = design(h, r, d, i, a, b)
    n = len(dev)
    keep = i < n
    assert np.array_equal(np.flatnonzero(keep), np.arange(keep.sum()))
    w = round_weights(d)[i] / np.bincount(i)[i]
    forward = np.full(len(d), -1, int)
    forward[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    columns = {"kinematic": np.arange(k), "context": np.arange(x.shape[1])}
    if ablate:
        columns = {"context": columns["context"]}
        for name, offsets in {"state": range(5), "facing": [5], "route": [6, 7]}.items():
            columns["without_" + name] = np.delete(columns["context"], k + np.array(offsets))
            columns["only_" + name] = np.r_[np.arange(k), k + np.array(offsets)]
    rows = []
    for split in ("teams", "maps"):
        pred = {name: np.full((keep.sum(), 4), np.nan) for name in columns}
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = np.flatnonzero(np.isin(i, tr[~same[tr]]))
                test = np.flatnonzero(np.isin(i, te[same[te]] if name else te))
                assert np.isin(forward[i[train]], tr[~same[tr]]).all()
                sample = np.random.default_rng(15 + f).choice(train, size=min(80000, len(train)), replace=False)
                wt = w[sample]
                for label, indices in columns.items():
                    model = HistGradientBoostingClassifier(
                        max_iter=45,
                        max_leaf_nodes=15,
                        min_samples_leaf=100,
                        early_stopping=False,
                        random_state=15,
                        l2_regularization=3,
                    )
                    model.fit(x[np.ix_(sample, indices)], t[sample], sample_weight=wt / wt.mean())
                    pred[label][test] = model.predict_proba(x[np.ix_(test, indices)])
                print(split, f, name, flush=True)
        for v in pred.values():
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
        if ablate:
            comparisons = [(name, "context") for name in columns if name != "context"]
        else:
            comparisons = [("kinematic", "context"), ("scene", "context"), ("context", "blend")]
            for label, v in pred.items():
                np.save(DEST / f"pairtrees-local-{split}-{label}.npy", v.astype(np.float32))
            prefix = "pairfuturemaps" if split == "maps" else "pairfuture"
            pred["scene"] = np.load(DEST / f"{prefix}-local-moving.npy")[i[keep], a[keep], b[keep]].astype(float)
            pred["blend"] = (pred["scene"] + pred["context"]) / 2
        for task, limit in [("all", 4), ("active", 3)]:
            loss = {}
            for key, v in pred.items():
                prob = v[:, :limit] / v[:, :limit].sum(1, keepdims=True)
                loss[key] = ((prob - np.eye(4)[t[keep], :limit]) ** 2).sum(-1)
            for group, side in [("team", a // 5 == b // 5), ("opponents", a // 5 != b // 5)]:
                valid = side[keep] & (t[keep] < limit)
                ix = i[keep][valid]
                count = np.bincount(ix, minlength=n)
                scores = {
                    key: np.bincount(ix, weights=v[valid], minlength=n) / count.clip(min=1) for key, v in loss.items()
                }
                for subset, mask in [("all", count > 0), ("quiet", (count > 0) & groups["quiet"][:n])]:
                    frame = dev[mask]
                    wt = weights(frame)
                    for ctrl, key in comparisons:
                        old, new = scores[ctrl][mask], scores[key][mask]
                        rows.append(
                            dict(
                                split=split,
                                task=task,
                                side=group,
                                group=subset,
                                control=ctrl,
                                recipe=key,
                                pairs=count[mask].sum(),
                                reference=wt @ old,
                                brier=wt @ new,
                                **interval(frame, wt, old - new),
                            )
                        )
        pd.DataFrame(rows).to_csv(DEST / ("pairablate.csv" if ablate else "pairtrees.csv"), index=False)


if __name__ == "__main__":
    main()
