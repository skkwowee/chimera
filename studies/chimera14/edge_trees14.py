"""Controlled test of pair geometry on a fixed seven-leaf development tree."""

import os
import time

import numpy as np
import pandas as pd
from blend14 import read
from edges14 import features
from features14 import OUT, development
from search14 import design, fit, round_weights, scoring, split


def main():
    d, h, _, y = development()
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    xyz = h[:, -5:, :, :3]
    direct = np.linalg.norm(xyz[:, :, :5, None] - xyz[:, :, None, 5:], axis=-1) / 1500
    live = h[:, -1, :, 5] > 0
    nav = np.load(OUT / "edges.npy")
    snap, trajectory = features(nav, live)
    straight = features(direct, live)
    with np.load(OUT / "local_features.npz") as f:
        common = design(f, "neutralW")
    weights = round_weights(d)
    probs = {"base": read(d, idx, "tree-neutralW-7-180", "endpoint")}
    dest = OUT / "edge_trials"
    dest.mkdir(exist_ok=True)
    for key, extra in [("route_now", [snap]), ("route_history", [snap, trajectory]), ("direct_history", straight)]:
        path = dest / f"{key}.npz"
        if not path.exists():
            x = np.column_stack([common, *extra])
            p = np.full((len(idx), 5), np.nan)
            for fold in range(8):
                if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
                    raise SystemExit("cutoff")
                tr, te = split(d, fold)
                p[te] = fit(x, y, tr, te, 7, [180], weights)[0]
                print(key, fold, flush=True)
            assert np.isfinite(p).all()
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, idx=idx, p=p)
            tmp.replace(path)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["idx"], idx)
            probs[key] = z["p"]
    rows = []
    for task in ["endpoint", "swing"]:
        take = idx if task == "endpoint" else idx[y[idx] < 3]
        scores = {}
        for name, p in probs.items():
            if task == "endpoint":
                scores[name] = scoring(d, y, take, p[take])
            else:
                swing = p[:, 0] + p[:, 2]
                q = np.column_stack([p[:, 1], swing])
                scores[name] = scoring(d, (y != 1).astype(int), take, (q / q.sum(1, keepdims=True))[take])
        for name, s in scores.items():
            diff = scores["base"] - s
            rows.append(
                dict(
                    task=task,
                    model=name,
                    windows=len(take),
                    series=len(s),
                    brier=s.mean(),
                    gain=diff.mean(),
                    improved=int((diff > 0).sum()),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "edge_trials.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
