"""Forecast live breaks before knowing who survives. One alert per round."""

import numpy as np
import pandas as pd
from crocoitebreaknet16 import FILE, NAMES, development, g, sample
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, p, v, y, ok, hit, shooter = [f[k] for k in ("s", "p", "v", "y", "ok", "hit", "shooter")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        named = dict(all=s >= 0, receiver=~shooter, shooter=shooter, hit=hit)
        plan = units(dict(r=ids), r, named)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            direct = bank.pop("direct", None)
            loss = {k: (pred - y) ** 2 for k, pred in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            if direct is not None:
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "direct",
                    dict(full=loss["full"][:, 1:2], direct=(direct - y[:, 1:2]) ** 2),
                    ["break32"],
                    "full",
                )
            for mode in ("full", "none", "reverse"):
                for k in (1, 2, 4):
                    pred = bank[mode][:, k]
                    for cut in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                        j = first(z, s, 0, v, pred, s >= 0, cut)
                        if not len(j):
                            continue
                        rows.append(
                            dict(
                                panel="first",
                                scope="all",
                                split=split,
                                design=mode,
                                endpoint=NAMES[k],
                                n=len(j),
                                possible=len(ids),
                                cut=cut,
                                forecast=pred[j].mean(),
                                hits=y[j, k].sum(),
                                available=ok[j].sum(),
                                casualty=y[j, 8:10].any(1).sum(),
                                **dict(zip(NAMES, y[j].sum(0), strict=True)),
                            )
                        )
                        if mode == "full" and split == "strict" and cut == 0.6 and k == 1:
                            for ix in (j[(y[j, 4] > 0)], j[(y[j, 1] == 0) & ok[j]], j[y[j, 8] > 0]):
                                for t in ix[:2]:
                                    print(
                                        d.iloc[z["r"][s[t]]][["demo", "round"]].tolist(),
                                        z["t"][s[t]],
                                        v[t],
                                        p[t],
                                        pred[t],
                                        y[t],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitebreakscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
