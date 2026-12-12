"""Exploratory sensitivity to offsets, tournament leverage and overlapping teams."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from acquire import lock, root


def summarize(d, teams):
    assert d.groupby("event").series.nunique().eq(1).all()
    g = (d.incumbent - d.candidate).groupby(d.event).mean()
    boot = np.random.default_rng(913).choice(g.to_numpy(), (20000, len(g))).mean(axis=1)
    omit = (g.sum() - g) / (len(g) - 1)
    disjoint = []
    for n in range(len(g), 0, -1):
        for group in combinations(g.index, n):
            if len(set().union(*(teams[e] for e in group))) == 2 * n:
                disjoint.append(float(g.loc[list(group)].mean()))
        if disjoint:
            break
    return dict(
        windows=len(d),
        gain=g.mean(),
        wins=int((g > 0).sum()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        omit_event_range=[omit.min(), omit.max()],
        disjoint_events=n,
        disjoint_sets=len(disjoint),
        disjoint_gain_range=[min(disjoint), max(disjoint)],
        disjoint_positive=sum(x > 0 for x in disjoint),
    )


def main():
    d = pd.read_csv(root / "predictions.csv")
    teams = {r["event"]: set(Path(r["maps"][0]["path"]).stem.split("-m1-")[0].split("-vs-")) for r in lock["cohort"]}
    assert all(len(t) == 2 for t in teams.values())
    result = dict(all_windows=summarize(d, teams))
    for start in range(4, 14, 2):
        offsets = list(range(start, 31, 10))
        result[",".join(map(str, offsets))] = summarize(d[d.seconds.isin(offsets)], teams)
    assert sum(x["windows"] for name, x in result.items() if name != "all_windows") == len(d)
    (root / "sensitivity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, r in result.items():
        print(
            name,
            r["gain"],
            r["wins"],
            r["interval"],
            r["omit_event_range"],
            r["disjoint_events"],
            r["disjoint_sets"],
            r["disjoint_gain_range"],
        )


if __name__ == "__main__":
    main()
