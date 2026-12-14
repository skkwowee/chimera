"""Inspect the value of player history under different route geometry."""

import numpy as np
import pandas as pd
from blend14 import read
from features14 import OUT, ROOT
from score_identity14 import FIXED, predictions
from search14 import scoring, target


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    h = np.load(ROOT / "history.npy", mmap_mode="r")[:, -1]
    route = np.load("outputs/chimera13/routes.npy", mmap_mode="r")[idx, -1, :, 2] * 1500
    live = h[..., 5] > 0
    dist = np.linalg.norm(h[:, :5, None, :3] - h[:, None, 5:, :3], axis=-1)
    direct = np.where(live[:, :5, None] & live[:, None, 5:], dist, np.inf).min((1, 2))
    shortest = np.where(live, route, np.inf).min(1)
    assert np.isfinite(shortest).all() and np.isfinite(direct).all()
    gap = shortest - direct
    masks = {"small_gap": gap < 500, "large_gap": gap >= 500}
    assert masks["large_gap"].sum() == 7143
    # Match observed round state before comparing frequencies, without using future labels.
    frame = d.iloc[idx].copy()
    frame["t"] = live[:, :5].sum(1)
    frame["ct"] = live[:, 5:].sum(1)
    frame["phase"] = h[:, 0, 13]
    frame["time"] = frame.seconds // 20
    frame["large"] = masks["large_gap"]
    frame["swing"] = np.isin(y[idx], [0, 2])
    keys = ["series", "demo", "distance", "t", "ct", "phase", "time"]
    records = []
    for width in [250, 100, 50]:
        frame["distance"] = (direct // width).astype(int)
        grouped = frame.groupby(keys + ["large"]).swing.agg(["mean", "size"]).unstack("large").dropna()
        weights = grouped["size"].min(axis=1)
        per_series = (
            grouped["mean"].mul(weights, axis=0).groupby(level=0).sum().div(weights.groupby(level=0).sum(), axis=0)
        )
        assert len(per_series) == 16
        records.extend(
            [
                dict(
                    distance_bin=width,
                    strata=len(grouped),
                    windows=int(grouped["size"].sum().sum()),
                    series=len(per_series),
                    small_gap_swing=per_series[False].mean(),
                    large_gap_swing=per_series[True].mean(),
                    higher_small=int((per_series[False] > per_series[True]).sum()),
                )
            ]
        )
    matched = pd.DataFrame(records)
    matched.to_csv(OUT / "detour_matched.csv", index=False)
    print(matched.to_string(index=False))
    rows = []
    for task in ["endpoint", "direction"]:
        kind, name, epoch = FIXED[task]
        truth = target(d, y, task)
        intact = read(d, idx, name, task).astype(float)
        static = predictions(d, idx, "static", kind, epoch, task).astype(float)
        for label, mask in masks.items():
            take = idx[mask & (truth[idx] >= 0)]
            a = scoring(d, truth, take, intact[take])
            b = scoring(d, truth, take, static[take])
            assert len(a) == len(b) == 16
            rows.append(
                dict(
                    task=task,
                    subset=label,
                    windows=len(take),
                    series=len(a),
                    intact=a.mean(),
                    static=b.mean(),
                    gain=(b - a).mean(),
                    improved=int((a < b).sum()),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "detour.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
