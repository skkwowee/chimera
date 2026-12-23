"""All-row accuracy and one chronological alert per round.
Sparse supervision is compared only on common endpoints."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import score, units
from crocoitedenselabel16 import FILE as LABEL
from crocoitedenselabel16 import NAMES, OUT
from crocoitedensenet16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(LABEL) as l:
        s, w, v, p, y, vacant, give, take, project = [
            f[k] for k in ("s", "w", "v", "p", "y", "vacant", "give", "take", "project")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        named = dict(all=s >= 0, original=w == v, relief=vacant & (w != v), project=project)
        plan = units(dict(r=ids), r, named)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            sparse = bank.pop("sparse")
            direct = bank.pop("direct")
            loss = {k: (a - y) ** 2 for k, a in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            common = [4, 5, 6, 10, 11, 12]
            score(
                rows,
                d,
                plan,
                split,
                "sparse",
                dict(full=loss["full"][:, common], sparse=((sparse - y) ** 2)[:, common]),
                [NAMES[i] for i in common],
                "full",
            )
            score(
                rows,
                d,
                plan,
                split,
                "direct",
                dict(full=loss["full"][:, 4:5], direct=(direct - y[:, 4:5]) ** 2),
                ["first"],
                "full",
            )
            for mode in ("full", "rays", "bearing"):
                for scope, k in (("relief", 7), ("relief", 8), ("relief", 4), ("original", 0), ("original", 4)):
                    pred = bank[mode][:, k]
                    time = l["at"] if k == 7 else l["stamp"] if k == 0 else give
                    for cut in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                        j = first(z, s, 32, w, pred, named[scope], cut)
                        if not len(j):
                            continue
                        hit = j[y[j, k] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                endpoint=NAMES[k],
                                scope=scope,
                                split=split,
                                design=mode,
                                cut=cut,
                                n=len(j),
                                possible=len(plan[scope][0]),
                                forecast=pred[j].mean(),
                                hits=len(hit),
                                lead=np.median(time[hit] - 32) if len(hit) else np.nan,
                                **dict(zip(NAMES, y[j].sum(0), strict=True)),
                            )
                        )
                        if split == "strict" and mode == "full" and k == 7 and cut == 0.3:
                            for group in (hit[give[hit] < take[hit]], hit[take[hit] < give[hit]], j[y[j, k] == 0]):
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
    pd.DataFrame(rows).to_csv(OUT / "crocoitedensescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
