"""Retrospective paired forecast updates. No model fitting or access to later frames at inference."""

import json

import numpy as np
import pandas as pd
from score import ROOT, compare, summarize

DEST = ROOT / "expanded"
KEY = ["series", "demo", "round"]


def transitions(d, h):
    assert len(d) == len(h) and not d.duplicated(KEY + ["seconds"]).any()
    keep = d.groupby(KEY).seconds.diff().eq(5)
    end = np.flatnonzero(keep)
    start = end - 1
    np.testing.assert_array_equal(h[start, -1], h[end, -11])
    np.testing.assert_array_equal(d.win.to_numpy()[start], d.win.to_numpy()[end])
    a = h[start, -1]
    b = h[end, -1]
    same_count = ((a[:, :, 5] > 0) == (b[:, :, 5] > 0)).all(1)
    same_obj = a[:, 0, 13] == b[:, 0, 13]
    same_health = (a[:, :, 5] == b[:, :, 5]).all(1)
    out = d.iloc[end].copy().reset_index(drop=True)
    out["stable"] = same_count & same_obj
    out["quiet"] = out.stable & same_health
    out["change_count"] = ~same_count
    out["change_objective"] = ~same_obj
    out["move"] = ((b[:, :, 5] > 0) & (np.linalg.norm(b[:, :, :3] - a[:, :, :3], axis=2) > 200)).sum(1)
    for name in ["state", "relational"]:
        old = d[name].to_numpy()[start]
        out[name + "_now"] = (out[name] - out.win) ** 2
        out[name + "_old"] = (old - out.win) ** 2
        out[name + "_shift"] = abs(out[name] - old)
        out[name + "_delta"] = out[name] - old
        out[name + "_past"] = old
    return out


def evaluate(group):
    cols = ["state_now", "state_old", "relational_now", "relational_old", "state_shift", "relational_shift"]
    t = summarize(group, cols)
    return dict(
        pairs=len(group),
        rounds=group.groupby(KEY).ngroups,
        series=len(t),
        folds=t.index.get_level_values(0).nunique(),
        means=t.mean().to_dict(),
        state_update=compare(t, "state_old", "state_now"),
        relational_update=compare(t, "relational_old", "relational_now"),
        incremental=compare(t, "state_now", "relational_now"),
    )


def calibration(d, name):
    # The same round and tournament weighting used for the Brier comparison.
    w = 1 / d.groupby(KEY).win.transform("size")
    w = w / w.groupby(d.series).transform("sum") / d.series.nunique()
    rows = []
    for bucket, x in d.groupby(np.minimum((d[name] * 10).astype(int), 9)):
        wt = w.loc[x.index]
        rows.append(
            dict(
                bin=int(bucket),
                windows=len(x),
                weight=float(wt.sum()),
                forecast=float(np.average(x[name], weights=wt)),
                observed=float(np.average(x.win, weights=wt)),
            )
        )
    return dict(bins=rows, absolute_gap=sum(r["weight"] * abs(r["observed"] - r["forecast"]) for r in rows))


def main():
    d = pd.read_csv(DEST / "predictions.csv")
    h = np.load(ROOT / "history.npy", mmap_mode="r")
    x = transitions(d, h)
    groups = {
        "all": x,
        "stable": x[x.stable],
        "quiet": x[x.quiet],
        "count_changed": x[x.change_count],
        "objective_changed": x[x.change_objective],
        "quiet_many_moves": x[x.quiet & (x.move >= 5)],
        "quiet_few_moves": x[x.quiet & (x.move < 5)],
    }
    result = {name: evaluate(group) for name, group in groups.items()}
    for name, r in result.items():
        print(
            name,
            r["pairs"],
            r["series"],
            *(round(r[k]["gain"], 6) for k in ["state_update", "relational_update", "incremental"]),
            round(r["means"]["state_shift"], 4),
            round(r["means"]["relational_shift"], 4),
        )
    result["calibration"] = {name: calibration(d, name) for name in ["state", "relational"]}
    result["gaps_skipped"] = len(d) - d.groupby(KEY).ngroups - len(x)
    (DEST / "advantage.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    x.to_csv(DEST / "transitions.csv", index=False)


if __name__ == "__main__":
    main()
