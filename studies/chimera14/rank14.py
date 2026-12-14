"""Development scores for complete prediction sets only. Never open the confirmation folder."""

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
from features14 import OUT, ROOT
from hazard14 import RECIPES as HAZARD
from history14 import RECIPES as PAST
from history14 import STAGES as PAST_STAGES
from horizon14 import RECIPES as HORIZON
from horizon14 import STAGES as HORIZON_STAGES
from intent14 import RECIPES as INTENT
from intent14 import STAGES as INTENT_STAGES
from joint14 import KINDS, SEEDS, STAGES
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
from search14 import TASKS, scoring, target
from shared14 import RECIPES as SHARED
from social14 import RECIPES as SOCIAL
from social14 import STAGES as SOCIAL_STAGES
from teammate14 import RECIPES as TEAMMATE
from teammate14 import STAGES as TEAMMATE_STAGES
from topology14 import RECIPES as TOPOLOGY
from tune14 import RECIPES
from tune14 import STAGES as TUNE_STAGES


def evaluate(d, y, idx, name, win, p):
    assert win.shape == (len(idx),) and p.shape == (len(idx), 5)
    assert np.isfinite(win).all() and np.allclose(p.sum(1), 1, atol=1e-6)
    direction = p[:, [0, 2]] / p[:, [0, 2]].sum(1, keepdims=True)
    rows = []
    for task, prob in zip(TASKS, [np.column_stack([1 - win, win]), p, direction], strict=True):
        series = scoring(d, target(d, y, task), idx, prob)
        rows.append(dict(task=task, name=name, brier=series.mean()))
    return rows


def neural(d, y, idx, folder, kinds, stages):
    rows = []
    for kind in kinds:
        stack = []
        for seed in SEEDS:
            pred = np.full((len(stages), len(idx), 6), np.nan)
            for fold in range(8):
                path = OUT / folder / f"{kind}-{seed}-{fold}.npz"
                if not path.exists():
                    break
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["idx"], np.flatnonzero(d.fold == fold))
                    pred[:, z["idx"], :] = z["p"]
            if np.isfinite(pred).all():
                stack.append(pred)
        if stack:
            for epoch, v in zip(stages, np.mean(stack, axis=0), strict=True):
                rows += evaluate(d, y, idx, f"{kind}-e{epoch}-n{len(stack)}", v[:, 0], v[:, 1:])
    return rows


def main():
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    idx = np.flatnonzero(d.fold >= 0)
    rows = []
    base = pd.read_csv(ROOT / "expanded/predictions.csv")
    with np.load("outputs/chimera13/held.npz") as z:
        rows += evaluate(d, y, idx, "reference", base.state.values, z["endpoint"])
    rows += neural(d, y, idx, "joint", KINDS, STAGES)
    rows += neural(d, y, idx, "tune", RECIPES, TUNE_STAGES)
    rows += neural(d, y, idx, "social", SOCIAL, SOCIAL_STAGES)
    rows += neural(d, y, idx, "past", PAST, PAST_STAGES)
    rows += neural(d, y, idx, "activity", ACTIVITY, ACTIVITY_STAGES)
    rows += neural(d, y, idx, "condition", CONDITION, CONDITION_STAGES)
    rows += neural(d, y, idx, "factor", FACTOR, FACTOR_STAGES)
    rows += neural(d, y, idx, "intent", INTENT, INTENT_STAGES)
    rows += neural(d, y, idx, "teammate", TEAMMATE, TEAMMATE_STAGES)
    rows += neural(d, y, idx, "early", EARLY, EARLY_STAGES)
    rows += neural(d, y, idx, "horizon", HORIZON, HORIZON_STAGES)
    rows += neural(d, y, idx, "rhythm", RHYTHM, RHYTHM_STAGES)
    rows += neural(d, y, idx, "proper", PROPER, PROPER_STAGES)
    rows += neural(d, y, idx, "relative", RELATIVE, RELATIVE_STAGES)
    rows += neural(d, y, idx, "coordinate", COORDINATE, COORDINATE_STAGES)
    rows += neural(d, y, idx, "pairnet", PAIRNET, PAIR_STAGES)
    rows += neural(d, y, idx, "occurrence", OCCURRENCE, PAIR_STAGES)
    rows += neural(d, y, idx, "shared", SHARED, PAIR_STAGES)
    rows += neural(d, y, idx, "topology", TOPOLOGY, PAIR_STAGES)
    rows += neural(d, y, idx, "roster", ROSTER, PAIR_STAGES)
    rows += neural(d, y, idx, "hazard", HAZARD, PAIR_STAGES)
    results = pd.DataFrame(rows)
    for file in [
        "trees.csv",
        "group_trees.csv",
        "history_trees.csv",
        "activity_trees.csv",
        "sync_trees.csv",
        "local_trees.csv",
        "rhythm_trees.csv",
        "branch_trees.csv",
    ]:
        if not (OUT / file).exists():
            continue
        tree = pd.read_csv(OUT / file)
        tree["name"] = "tree-" + tree.features + "-" + tree.leaves.astype(str) + "-" + tree.iterations.astype(str)
        results = pd.concat([results, tree[["task", "name", "brier"]]], ignore_index=True)
    results = results.sort_values(["task", "brier"])
    results.to_csv(OUT / "development.csv", index=False)
    print(results[results.name == "reference"].to_string(index=False))
    print(results.groupby("task").head(4).to_string(index=False))


if __name__ == "__main__":
    main()
