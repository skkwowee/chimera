"""Compare exact timing bins, direct probability and their mixture.
All predictions use the same +32 candidate population."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import score, units
from crocoitepreaimaudit16 import OUT
from crocoitepreaimcombat16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, w, v, p, y, vacant, give, take, project = [
            f[key] for key in ("s", "w", "v", "p", "labels", "vacant", "give", "take", "project")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        named = dict(all=s >= 0, original=w == v, relief=vacant & (w != v), project=project, other=~project)
        plan = units(dict(r=ids), r, named)
        true = y[:, 4:13]
        np.testing.assert_array_equal(true[:, 1:5].sum(1), y[:, 0])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            loss = {}
            pred = {}
            for mode, b in bank.items():
                pred[mode] = b[:, 0]
                if mode == "direct":
                    continue
                prob = b[:, 4:13] / b[:, 4:13].sum(1, keepdims=True)
                pred[mode + "_clock"] = prob[:, 1:5].sum(1)
                err = (b - y) ** 2
                loss[mode] = np.c_[err[:, :4], ((prob - true) ** 2).sum(1), err[:, 13:]]
            score(
                rows,
                d,
                plan,
                split,
                "events",
                loss,
                ["first", "second", "tie", "clean", "clock", "give", "take", "dead", "kill", "trade", "traded", "help"],
                "full",
            )
            pred["mean"] = (pred["full"] + pred["full_clock"]) / 2
            score(
                rows,
                d,
                plan,
                split,
                "odds",
                {k: ((a - y[:, 0]) ** 2)[:, None] for k, a in pred.items()},
                ["first"],
                "full",
            )
            for mode in ("full", "base", "full_clock"):
                for scope in ("all", "relief", "original"):
                    for cut in (0.2, 0.3, 0.4, 0.5, 0.6):
                        j = first(z, s, 32, w, pred[mode], named[scope], cut)
                        if not len(j):
                            continue
                        hit = j[give[j] < take[j]]
                        rows.append(
                            dict(
                                panel="alert",
                                scope=scope,
                                split=split,
                                design=mode,
                                cut=cut,
                                n=len(j),
                                possible=len(plan[scope][0]),
                                forecast=pred[mode][j].mean(),
                                hits=len(hit),
                                lead=np.median(give[hit] - 32) if len(hit) else np.nan,
                                clean=y[j, 3].sum(),
                                beaten=y[j, 1].sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepreaimclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
