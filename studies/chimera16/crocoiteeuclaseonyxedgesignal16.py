"""Direct state and engagement graph comparisons. All scalings fitted on train."""

import numpy as np
import pandas as pd
from crocoiteeuclaselapisisolate16 import m
from crocoiteeuclaseonyxedgecue16 import FILE, MODES, OUT
from crocoiteeuclaseopalscore16 import SPLITS, load, losses, score
from crocoitefeedscore16 import units


def signed(v):
    a = v.reshape(len(v), 2, 5, -1)
    return a[:, 1].sum(1) - a[:, 0].sum(1)


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    row = b["state"]
    label = signed(b["y"].any(2)).ravel()
    win = b["win"]
    with np.load(FILE) as a:
        common = signed(a["edge_team"])
        inputs = {mode: signed(a[mode + "_team"]) for mode in MODES if mode not in ("pad", "direct")}
    inputs.update(state=np.zeros((len(row), 0)), pressure=common[:, [0, 3]], single=common[:, [0, 2, 3]])
    focus = np.abs(common[:, 2]) > 0.001
    print(focus.sum(), len(np.unique(r[focus])), np.corrcoef(common[:, 0], common[:, 2])[0, 1])
    slices = units(dict(r=ids), r, dict(active=focus))
    rows = []
    for split in SPLITS:
        key = split + "_"
        val = {}
        for mode, features in inputs.items():
            target = np.zeros((len(row), 2))
            for train, test in zip(b[key + "tr"], b[key + "te"], strict=True):
                xx, st = m.transform(row, train)
                # Use a fixed unit scale on bounded pressure features, including rare cues.
                x = np.c_[xx, 3 * features[train]]
                q = np.c_[st(row[test]), 3 * features[test]]
                beta = m.logistic(x, win[train], penalty=120)
                target[test, 0] = m.expit(q @ beta)
                ridge = np.linalg.solve(x.T @ x + 120 * np.eye(x.shape[1]), x.T @ label[train])
                target[test, 1] = q @ ridge
            val[mode] = np.c_[losses(win, target[:, 0]), (label - target[:, 1]) ** 2]
        for ref in ("state", "pressure", "edge"):
            score(rows, d, {"all": plan["all"], **slices}, split, "direct", val, ["win", "log", "swing"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseonyxedgesignal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
