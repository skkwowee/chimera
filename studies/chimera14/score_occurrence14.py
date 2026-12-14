"""Fixed-epoch development comparison of conditional swing and direction supervision."""

import argparse

import numpy as np
import pandas as pd
from blend14 import read
from features14 import OUT
from loss_parts14 import average
from search14 import branches, scoring


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--shared", action="store_true")
    group.add_argument("--topology", action="store_true")
    group.add_argument("--roster", action="store_true")
    group.add_argument("--hazard", action="store_true")
    args = parser.parse_args()
    epoch = 8 if args.hazard else 12
    shared = args.shared
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    change, direction = branches(y)[2:]
    rows = []
    pairs = [
        ("pairCurrent", "changeCurrent"),
        ("pairSequence", "changeSequence"),
        ("pairCurrent", "changeBoth"),
    ]
    if shared:
        pairs = [("unlinked", "shared"), ("pairCurrent", "shared"), ("changeBoth", "sharedBoth")]
    if args.topology:
        pairs = [("shapeZero", "shape"), ("shared", "shape"), ("sharedBoth", "shapeBoth")]
    if args.roster:
        pairs = [("shared", "rosterAux"), ("rosterAux", "rosterMix"), ("sharedBoth", "rosterBoth")]
    if args.hazard:
        pairs = [("rosterSeparate", "rosterBoth"), ("rosterBoth", "rosterSplit"), ("rosterBoth", "rosterHazard")]
    for control, trial in pairs:
        base = {}
        for name in [control, trial]:
            p = read(d, idx, f"{name}-e{epoch}-n3", "endpoint").astype(float)
            for task, truth in [("endpoint", y), ("swing", change), ("direction", direction)]:
                take = idx[truth[idx] >= 0]
                q = p[take]
                extra = {}
                if task == "swing":
                    q = np.column_stack([q[:, 1], q[:, 0] + q[:, 2]])
                    called = q[:, 1] > q[:, 0]
                    actual = truth[take] == 1
                    tp, rate, prevalence = average(d.iloc[take], np.column_stack([called & actual, called, actual]))
                    extra = dict(recall=tp / prevalence, precision=tp / rate)
                elif task == "direction":
                    q = q[:, [0, 2]]
                scores = scoring(d, truth, take, q / q.sum(1, keepdims=True))
                if name == control:
                    base[task] = scores
                diff = base[task] - scores
                rows.append(
                    dict(
                        control=control,
                        model=name,
                        task=task,
                        windows=len(take),
                        series=len(scores),
                        brier=scores.mean(),
                        gain=diff.mean(),
                        improved=int((diff > 0).sum()),
                        **extra,
                    )
                )
    table = pd.DataFrame(rows).drop_duplicates()
    filename = next((k for k, v in vars(args).items() if v), "occurrence")
    table.to_csv(OUT / f"{filename}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
