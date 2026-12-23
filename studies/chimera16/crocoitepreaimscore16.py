"""Unconditional first damage after +32. Count same-tick ties separately.
The audit groups exact timestamps relative to the two sampled rays."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import score, units
from crocoiteonairpair16 import events
from crocoitepreaimaudit16 import NAMES, OUT
from crocoitepreaimphys16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, w, v, p, y, vacant, give, take, time, project = [
            f[key] for key in ("s", "w", "v", "p", "y", "vacant", "give", "take", "time", "project")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        named = dict(all=s >= 0, original=w == v, relief=vacant & (w != v), project=project, other=~project)
        plan = units(dict(r=ids), r, named)
        count = events(z)
        clock = (100 * z["r"][s].astype(np.int64) + p) * 10**7 + z["t"][s]
        fatal = count("dead", give.clip(max=128) - 1, give.clip(max=128), clock) > 0
        for scope, mask in named.items():
            for lo, hi in ((32, 48), (48, 64), (64, 96), (96, 128)):
                j = np.flatnonzero(mask & (give < take) & (give > lo) & (give <= hi))
                rows.append(
                    dict(
                        panel="audit",
                        scope=scope,
                        low=lo,
                        high=hi,
                        n=len(j),
                        missing=(time[j] == 999).sum(),
                        fatal=fatal[j].sum(),
                        missing_fatal=(fatal[j] & (time[j] == 999)).sum(),
                        prior=(time[j] > give[j]).sum(),
                        same=(time[j] == give[j]).sum(),
                    )
                )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            direct = bank.pop("direct", None)
            loss = {k: (a - y) ** 2 for k, a in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            if direct is not None:
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "direct",
                    dict(full=loss["full"][:, :1], direct=(direct - y[:, :1]) ** 2),
                    ["first"],
                    "full",
                )
            for mode in ("full", "current", "base"):
                pred = bank[mode][:, 0]
                for scope in ("all", "relief", "original"):
                    for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                        j = first(z, s, 32, w, pred, named[scope], cut)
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
                                forecast=pred[j].mean(),
                                hits=len(hit),
                                lead=np.median(give[hit] - 32) if len(hit) else np.nan,
                                **dict(zip(NAMES, y[j].sum(0), strict=True)),
                            )
                        )
                        if split == "strict" and mode == "full" and scope == "relief" and cut == 0.4:
                            for group in (hit, j[take[j] < give[j]], j[(take[j] == 999) & (give[j] == 999)]):
                                for i in group[:2]:
                                    print(
                                        d.iloc[z["r"][s[i]]][["demo", "round"]].tolist(),
                                        z["t"][s[i]] + 32,
                                        w[i],
                                        v[i],
                                        p[i],
                                        pred[i],
                                        time[i],
                                        give[i],
                                        take[i],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepreaimscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
