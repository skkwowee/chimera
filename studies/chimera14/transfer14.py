"""Compare earlier and later development mixtures on the same observed states."""

import argparse
import json

import numpy as np
import pandas as pd
from features14 import HERE, OUT, ROOT
from reconcile14 import original, unseen
from search14 import branches, scoring
from slices14 import slices


def forecasts(d, idx, y, stage, excluded):
    if excluded:
        p = unseen(d, idx, stage)
        reference = pd.read_csv(OUT / f"unseen{stage}/summary.csv").set_index("task").candidate
    else:
        p = original(d, idx, stage)
        specs = json.loads((HERE / f"development/pool{stage}.json").read_text())
        reference = {k: v["brier"] for k, v in specs.items()}
    for name in ("endpoint", "direction"):
        take = idx[y[name][idx] >= 0]
        np.testing.assert_allclose(scoring(d, y[name], take, p[name][take]).mean(), reference[name])
    q = p["endpoint"]
    swing = np.column_stack([q[:, 1], q[:, 0] + q[:, 2]])
    p["swing"] = swing / swing.sum(1, keepdims=True)
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--excluded", action="store_true")
    excluded = parser.parse_args().excluded
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    labels = np.load(OUT / "labels.npy")
    swing, direction = branches(labels)[2:]
    y = dict(endpoint=labels, swing=swing, direction=direction)
    h = np.load(ROOT / "history.npy", mmap_mode="r")
    masks = slices(h)
    masks.update(
        {f"omit_{name}": d.iloc[idx]["map"].to_numpy() != name for name in sorted(d.iloc[idx]["map"].unique())}
    )
    p = {stage: forecasts(d, idx, y, stage, excluded) for stage in [13, 18]}
    rows = []
    for task, truth in y.items():
        for label, mask in masks.items():
            take = idx[mask & (truth[idx] >= 0)]
            earlier, later = [scoring(d, truth, take, p[stage][task][take]) for stage in (13, 18)]
            gain = earlier - later
            assert gain.notna().all()
            lo, hi = np.quantile(
                np.random.default_rng(1414).choice(gain.to_numpy(), (20000, len(gain))).mean(1), [0.025, 0.975]
            )
            rows.append(
                dict(
                    task=task,
                    subset=label,
                    windows=len(take),
                    series=len(gain),
                    pass13=earlier.mean(),
                    pass18=later.mean(),
                    gain=gain.mean(),
                    lower=lo,
                    upper=hi,
                    improved=int((gain > 0).sum()),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / ("transfer_excluded.csv" if excluded else "transfer.csv"), index=False)
    print(frame[frame.subset.isin(["all", "full_rosters", "uneven"])].to_string(index=False))
    print(frame[frame.subset.str.startswith("omit_")].groupby("task").gain.agg(["min", "max"]))


if __name__ == "__main__":
    main()
