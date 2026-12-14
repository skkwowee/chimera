"""Development-only staged tree search, preserving per-fold predictions."""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from features14 import OUT

sys.path.insert(0, str(OUT / "deps"))
from expand import split
from score import summarize
from sklearn.ensemble import HistGradientBoostingClassifier

SETS = {
    "state": ["state"],
    "context": ["state", "phase", "economy"],
    "space": ["state", "phase", "economy", "route"],
    "motion": ["state", "phase", "economy", "route", "motion"],
    "all": ["state", "phase", "economy", "route", "motion", "pose"],
}
TASKS = ["win", "endpoint", "direction"]
STAGES = [25, 50, 100, 180]


MORE = {"group": [*SETS["all"], "social"], "compact": [*SETS["space"], "social"]}
SETS.update(MORE)
SETS.update({k + "W": SETS[k] for k in ["all", "group", "compact"]})


HISTORY = {"priorW": "group", "prior": "group", "briefW": "compact", "basicW": "all"}
SETS.update({key: [*SETS[base], "prior"] for key, base in HISTORY.items()})


ACTIVITY_TREES = {
    "activeW": [*SETS["priorW"], "activity"],
    "active": [*SETS["compact"], "activity"],
    "clockW": [*SETS["group"], "clock"],
    "paceW": [*SETS["group"], "pace"],
}
SETS.update(ACTIVITY_TREES)
SYNC_TREES = {
    "syncW": [*SETS["activeW"], "sync"],
    "sync": [*SETS["active"], "sync"],
    "tempoW": [*SETS["space"], "clock", "activity", "sync"],
}
SETS.update(SYNC_TREES)
RHYTHM_TREES = {
    "rhythmW": [*SETS["activeW"], "rhythm"],
    "quietW": [*SETS["activeW"], "rhythm", "quiet"],
    "quiet": [*SETS["compact"], "rhythm", "quiet"],
}
SETS.update(RHYTHM_TREES)
NO_MAP = ["neutral", "phase", "economy", "route", "motion", "posture", "social", "prior", "activity"]
LOCAL_TREES = {
    "neutralW": NO_MAP,
    "localW": [*NO_MAP, "relative"],
    "local": ["neutral", "phase", "economy", "route", "social", "relative"],
}
SETS.update(LOCAL_TREES)
BRANCH_TREES = {"branchW": "activeW", "branchClockW": "clockW", "branchPriorW": "priorW", "branchSyncW": "syncW"}
SETS.update({key: SETS[source] for key, source in BRANCH_TREES.items()})


def round_weights(d):
    return 16 / d.groupby(["series", "demo", "round"]).series.transform("size").to_numpy()


def design(blocks, kind):
    return np.column_stack([blocks[kind_] for kind_ in SETS[kind]])


def target(d, y, task):
    if task == "win":
        return d.win.to_numpy()
    if task == "endpoint":
        return y
    if task == "direction":
        return np.where(np.isin(y, [0, 2]), (y == 2).astype(int), -1)
    raise ValueError(task)


def fit(x, y, tr, te, leaves, stages, weights=None):
    tr = tr[y[tr] >= 0]
    model = HistGradientBoostingClassifier(
        max_leaf_nodes=leaves,
        learning_rate=0.065,
        l2_regularization=8,
        max_iter=max(stages),
        min_samples_leaf=60,
        early_stopping=False,
        random_state=1414,
        max_bins=96,
    )
    w = None if weights is None else weights[tr] / weights[tr].mean()
    model.fit(x[tr], y[tr], sample_weight=w)
    return np.stack([v for i, v in enumerate(model.staged_predict_proba(x[te]), 1) if i in stages])


def branches(y):
    return (
        np.where(y >= 0, (y >= 3).astype(int), -1),
        np.where(y >= 3, y - 3, -1),
        np.where((y >= 0) & (y < 3), (y != 1).astype(int), -1),
        np.where(np.isin(y, [0, 2]), (y == 2).astype(int), -1),
    )


def compose(end, winner, swing, up):
    change = (1 - end) * swing
    return np.stack(
        [change * (1 - up), (1 - end) * (1 - swing), change * up, end * (1 - winner), end * winner], axis=-1
    )


def tree_fit(kind, task, x, y, tr, te, leaves, stages, weights):
    if kind not in BRANCH_TREES:
        return fit(x, y, tr, te, leaves, stages, weights)
    assert task == "endpoint"
    predictions = []
    for label in branches(y):
        if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
            raise SystemExit("cutoff")
        predictions.append(fit(x, label, tr, te, leaves, stages, weights)[..., 1])
    return compose(*predictions)


def scoring(d, y, idx, v):
    assert np.allclose(v.sum(-1), 1) and np.isfinite(v).all()
    truth = y[idx]
    loss = ((v - np.eye(v.shape[-1])[truth]) ** 2).sum(1) / (2 if v.shape[-1] == 2 else 1)
    frame = d.iloc[idx].copy()
    frame["loss"] = loss
    return summarize(frame[truth >= 0], ["loss"]).loss


def run(kinds=("space", "context", "state", "motion", "all"), folder="trees", source="features.npz", tasks=TASKS):
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    idx = np.flatnonzero(d.fold >= 0)
    assert np.array_equal(idx, np.arange(len(idx)))
    result = []
    dest = OUT / folder
    dest.mkdir(exist_ok=True)
    with np.load(OUT / source) as blocks:
        for leaves in [7, 15, 4]:
            for kind in kinds:
                weights = round_weights(d) if kind.endswith("W") else None
                x = design(blocks, kind)
                for task in tasks:
                    path = dest / f"{task}-{kind}-{leaves}.npz"
                    truth = target(d, y, task)
                    if not path.exists():
                        probs = np.full((len(STAGES), len(idx), 5 if task == "endpoint" else 2), np.nan)
                        for fold in range(8):
                            if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
                                raise SystemExit("cutoff")
                            tr, te = split(d, fold)
                            probs[:, te] = tree_fit(kind, task, x, truth, tr, te, leaves, STAGES, weights)
                        np.savez_compressed(path.with_suffix(".tmp.npz"), p=probs, idx=idx)
                        path.with_suffix(".tmp.npz").replace(path)
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["idx"], idx)
                        for stage, p in zip(STAGES, z["p"], strict=True):
                            series = scoring(d, truth, idx, p)
                            result.append(
                                dict(
                                    task=task,
                                    features=kind,
                                    leaves=leaves,
                                    iterations=stage,
                                    brier=float(series.mean()),
                                )
                            )
                    best = min(result[-len(STAGES) :], key=lambda r: r["brier"])
                    print(json.dumps(best), flush=True)
                    pd.DataFrame(result).to_csv(OUT / f"{folder}.csv", index=False)


if __name__ == "__main__":
    run()
