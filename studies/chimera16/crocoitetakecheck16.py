"""Measure forecasts by original player and teammate. One call per round
at the actual decision clock, with no selection by later survival."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitetakeaim16 import FILE
from crocoitetakenet16 import NAMES, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, q, w, p, v, y, vacant, peer, time = [f[k] for k in ("s", "q", "w", "p", "v", "y", "vacant", "peer", "time")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        team = w != v
        named = dict(
            all=s >= 0,
            original=~team,
            teammate=team,
            returner=~team & vacant,
            relief=team & vacant,
            donors=team & vacant & f["donor"],
            edge=team & vacant & f["edge"],
        )
        plan = units(dict(r=ids), r, named)
        for name, mask in named.items():
            b = np.flatnonzero(mask)
            rows.append(
                dict(
                    panel="observed",
                    scope=name,
                    n=len(b),
                    possible=len(plan[name][0]),
                    decisions=len(np.unique(q[b])),
                    **dict(zip(NAMES, y[b].sum(0), strict=True)),
                )
            )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            direct = bank.pop("direct", None)
            loss = {k: (pred - y) ** 2 for k, pred in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            score(rows, d, plan, split, "field", {k: loss[k] for k in ("edge", "base")}, NAMES, "edge")
            if direct is not None:
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "direct",
                    dict(full=loss["full"][:, 2:3], direct=(direct - y[:, 2:3]) ** 2),
                    ["either"],
                    "full",
                )
            for mode in ("full", "base", "edge"):
                for scope, k in (("returner", 2), ("relief", 18), ("teammate", 2), ("teammate", 16)):
                    pred = bank[mode][:, k]
                    for cut in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                        j = first(z, s, 32, w, pred, named[scope], cut)
                        if not len(j):
                            continue
                        good = j[y[j, k] > 0]
                        lead = np.median(time[good] - 32) if len(good) else np.nan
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
                                lead=lead,
                                **dict(zip(NAMES, y[j].sum(0), strict=True)),
                            )
                        )
                        if (
                            mode == "full"
                            and split == "strict"
                            and ((cut == 0.3 and k == 18) or (cut == 0.6 and k == 2))
                        ):
                            for ix in (good[y[good, 16] > 0], good[y[good, 17] > 0], j[y[j, k] == 0]):
                                for a in ix[:2]:
                                    print(
                                        scope,
                                        d.iloc[z["r"][s[a]]][["demo", "round"]].tolist(),
                                        z["t"][s[a]] + 32,
                                        w[a],
                                        v[a],
                                        p[a],
                                        pred[a],
                                        time[a],
                                        y[a].astype(int),
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitetakecheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
