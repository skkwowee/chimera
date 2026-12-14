"""Compare convex mixtures on complete development predictions only."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from activity14 import RECIPES as ACTIVITY
from activity14 import STAGES as ACTIVITY_STAGES
from condition14 import RECIPES as CONDITION
from condition14 import STAGES as CONDITION_STAGES
from coordinate14 import RECIPES as COORDINATE
from coordinate14 import STAGES as COORDINATE_STAGES
from early14 import RECIPES as EARLY
from early14 import STAGES as EARLY_STAGES
from factor14 import RECIPES as FACTOR
from factor14 import STAGES as FACTOR_STAGES
from features14 import HERE, OUT
from hazard14 import RECIPES as HAZARD
from history14 import RECIPES as PAST
from history14 import STAGES as PAST_STAGES
from horizon14 import RECIPES as HORIZON
from horizon14 import STAGES as HORIZON_STAGES
from intent14 import RECIPES as INTENT
from intent14 import STAGES as INTENT_STAGES
from joint14 import SEEDS, STAGES
from occurrence14 import RECIPES as OCCURRENCE
from pairnet14 import RECIPES as PAIRNET
from pairnet14 import STAGES as PAIR_STAGES
from proper14 import RECIPES as PROPER
from proper14 import STAGES as PROPER_STAGES
from relative14 import RECIPES as RELATIVE
from relative14 import STAGES as RELATIVE_STAGES
from rhythm14 import RECIPES as RHYTHM
from rhythm14 import STAGES as RHYTHM_STAGES
from roster14 import RECIPES as ROSTER
from search14 import (
    ACTIVITY_TREES,
    BRANCH_TREES,
    HISTORY,
    LOCAL_TREES,
    RHYTHM_TREES,
    SYNC_TREES,
    TASKS,
    scoring,
    target,
)
from search14 import STAGES as TREE_STAGES
from shared14 import RECIPES as SHARED
from social14 import RECIPES as SOCIAL
from social14 import STAGES as SOCIAL_STAGES
from teammate14 import RECIPES as TEAMMATE
from teammate14 import STAGES as TEAMMATE_STAGES
from topology14 import RECIPES as TOPOLOGY
from tune14 import RECIPES
from tune14 import STAGES as TUNE_STAGES


def project(p, task):
    if task == "win":
        return np.column_stack((1 - p[:, 0], p[:, 0]))
    if task == "endpoint":
        return p[:, 1:]
    if task != "direction":
        raise ValueError(task)
    q = p[:, [1, 3]]
    return q / q.sum(1, keepdims=True)


def read(d, idx, name, task):
    if name.startswith("tree-"):
        _, kind, leaves, stage = name.split("-")
        folder = "group_trees" if kind.endswith("W") or kind in ("group", "compact") else "trees"
        if kind in HISTORY:
            folder = "history_trees"
        if kind in ACTIVITY_TREES:
            folder = "activity_trees"
        if kind in SYNC_TREES:
            folder = "sync_trees"
        if kind in BRANCH_TREES:
            folder = "branch_trees"
        if kind in RHYTHM_TREES:
            folder = "rhythm_trees"
        if kind in LOCAL_TREES:
            folder = "local_trees"
        with np.load(OUT / folder / f"{task}-{kind}-{leaves}.npz") as z:
            np.testing.assert_array_equal(z["idx"], idx)
            return z["p"][TREE_STAGES.index(int(stage))]
    kind, epoch, n = name.split("-")
    assert n == "n3"
    folder, stages = ("tune", TUNE_STAGES) if kind in RECIPES else ("joint", STAGES)
    if kind in SOCIAL:
        folder, stages = "social", SOCIAL_STAGES
    if kind in PAST:
        folder, stages = "past", PAST_STAGES
    if kind in ACTIVITY:
        folder, stages = "activity", ACTIVITY_STAGES
    if kind in CONDITION:
        folder, stages = "condition", CONDITION_STAGES
    if kind in FACTOR:
        folder, stages = "factor", FACTOR_STAGES
    if kind in INTENT:
        folder, stages = "intent", INTENT_STAGES
    if kind in TEAMMATE:
        folder, stages = "teammate", TEAMMATE_STAGES
    if kind in EARLY:
        folder, stages = "early", EARLY_STAGES
    if kind in HORIZON:
        folder, stages = "horizon", HORIZON_STAGES
    if kind in RHYTHM:
        folder, stages = "rhythm", RHYTHM_STAGES
    if kind in PROPER:
        folder, stages = "proper", PROPER_STAGES
    if kind in RELATIVE:
        folder, stages = "relative", RELATIVE_STAGES
    if kind in TOPOLOGY:
        folder, stages = "topology", PAIR_STAGES
    if kind in HAZARD:
        folder, stages = "hazard", PAIR_STAGES
    if kind in ROSTER:
        folder, stages = "roster", PAIR_STAGES
    if kind in SHARED:
        folder, stages = "shared", PAIR_STAGES
    if kind in PAIRNET:
        folder, stages = "pairnet", PAIR_STAGES
    if kind in OCCURRENCE:
        folder, stages = "occurrence", PAIR_STAGES
    if kind in COORDINATE:
        folder, stages = "coordinate", COORDINATE_STAGES
    pred = np.full((len(SEEDS), len(idx), 6), np.nan, dtype=np.float32)
    for i, seed in enumerate(SEEDS):
        for fold in range(8):
            with np.load(OUT / folder / f"{kind}-{seed}-{fold}.npz") as z:
                np.testing.assert_array_equal(z["idx"], np.flatnonzero(d.fold == fold))
                pred[i, z["idx"]] = z["p"][stages.index(int(epoch[1:]))]
    assert np.isfinite(pred).all()
    return project(pred.mean(0), task)


def main():
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    ranks = pd.read_csv(HERE / "development/round1.csv" if args.first else OUT / "development.csv")
    results = []
    for task in TASKS:
        truth = target(d, y, task)
        sub = ranks[ranks.task == task]
        neural = sub[sub.name.str.endswith("-n3")]
        # Keep one epoch per neural recipe and three leading tree configurations.
        pool = pd.concat(
            [neural.loc[~neural.name.str.split("-").str[0].duplicated()], sub[sub.name.str.startswith("tree-")].head(3)]
        )
        pred = {}
        for row in pool.itertuples():
            v = read(d, idx, row.name, task)
            np.testing.assert_allclose(scoring(d, truth, idx, v).mean(), row.brier, atol=1e-8)
            pred[row.name] = v.astype(float)
        for a, b in combinations(pred, 2):
            for w in [0.25, 0.5, 0.75]:
                p = w * pred[a] + (1 - w) * pred[b]
                scores = scoring(d, truth, idx, p)
                results.append(dict(task=task, a=a, b=b, weight_a=w, brier=scores.mean()))
    result = pd.DataFrame(results).sort_values(["task", "brier"])
    result.to_csv(OUT / "blends.csv", index=False)
    print(result.groupby("task").head(2).to_string(index=False))


if __name__ == "__main__":
    main()
