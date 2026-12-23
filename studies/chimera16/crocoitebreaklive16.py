"""Compare live landmark histories at +32 on identical rows."""

import numpy as np
import pandas as pd
from crocoitebreakland16 import FILE, NAMES, OUT, development, g, sample
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, p, v, y, pre, hit, shooter, path = [f[k] for k in ("s", "p", "v", "y", "pre", "hit", "shooter", "path")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        lost = path[:, 1] > 0
        early = path[:, 0] > 0
        named = dict(all=s >= 0, receiver=~shooter, shooter=shooter, hit=hit | pre, blocked=lost, open=~lost)
        plan = units(dict(r=ids), r, named)
        for name, mask in dict(
            all=s >= 0,
            held=~early & ~lost,
            late=~early & lost,
            early=early & lost,
            reopen=early & ~lost,
            mover=path[:, 4] > 0,
            observer=path[:, 5] > 0,
            smoke=lost & (path[:, 6] == 0),
        ).items():
            for group, subset in dict(all=s >= 0, receiver=~shooter, shooter=shooter, hit=hit | pre).items():
                j = np.flatnonzero(mask & subset)
                rows.append(
                    dict(
                        panel="observed",
                        scope=group,
                        design=name,
                        n=len(j),
                        rounds=len(np.unique(r[j])),
                        **dict(zip(NAMES, y[j].sum(0), strict=True)),
                    )
                )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            solo = bank.pop("solo")
            direct = bank.pop("direct")
            loss = {k: (pred - y) ** 2 for k, pred in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            score(
                rows,
                d,
                plan,
                split,
                "direct",
                dict(
                    full=loss["full"][:, :1],
                    now=loss["now"][:, :1],
                    direct=(direct - y[:, :1]) ** 2,
                    solo=(solo - y[:, :1]) ** 2,
                ),
                ["win"],
                "full",
            )
            for mode in ("full", "now"):
                for k in (1, 5, 6):
                    pred = bank[mode][:, k]
                    for cut in (0.1, 0.3, 0.5, 0.7, 0.8):
                        for scope in ("blocked", "open"):
                            j = first(z, s, 32, v, pred, named[scope], cut)
                            if not len(j):
                                continue
                            rows.append(
                                dict(
                                    panel="first",
                                    scope=scope,
                                    split=split,
                                    design=mode,
                                    endpoint=NAMES[k],
                                    n=len(j),
                                    possible=len(plan[scope][0]),
                                    cut=cut,
                                    forecast=pred[j].mean(),
                                    hits=y[j, k].sum(),
                                    **dict(zip(NAMES, y[j].sum(0), strict=True)),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitebreaklive.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
