"""Matched objective and round-win scoring and review calls."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitepursejoint16 import FILE as JOINT
from crocoitepursesite16 import FILE
from crocoitepursestate16 import FILE as STATE
from crocoitepursestate16 import development, plan, sample
from crocoitepursevalue16 import FILE as VALUE


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(JOINT) as b, np.load(STATE) as a, np.load(VALUE) as v:
        s = f["s"]
        for u in (a, b, v):
            np.testing.assert_array_equal(u["s"], s)
        y = f["y"]
        np.testing.assert_array_equal(y[:, 3], b["plant"])
        more = units(dict(r=a["ids"]), a["r"], dict(held=b["has"], drop=b["released"], alt=b["alt"], zone=b["zone"]))
        plans = plan(a) | more
        common = {k: plans[k] for k in ("all", "first", "late", "held", "drop", "alt")}
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            loss = {k: (p - y) ** 2 for k, p in pred.items()}
            score(rows, d, common, split, "site", loss, ["four", "eight", "sixteen", "plant", "win"], "full")
            score(rows, d, common, split, "holder", loss, ["four", "eight", "sixteen", "plant", "win"], "carrier")
            plant = {k[len(key) :]: b[k] for k in b.files if k.startswith(key) and k.endswith(("plant", "pre"))}
            plant["gpu"] = pred["full"][:, 3]
            score(
                rows,
                d,
                common,
                split,
                "plant",
                {k: ((p - y[:, 3]) ** 2)[:, None] for k, p in plant.items()},
                ["plant"],
                "fullplant",
            )
            val = {k[len(key) :]: b[k] for k in b.files if k.startswith(key) and not k.endswith(("plant", "pre"))}
            val.update(gpu=pred["full"][:, 4], econ=v[key + "both"], prior=v[key + "pressure"])
            costs = {k: ((p - y[:, 4]) ** 2)[:, None] for k, p in val.items()}
            for ref in ("fulljoint", "fullpath"):
                score(rows, d, common, split, "odds", costs, ["win"], ref)
            tick = z["t"][s]
            r = z["r"][s]
            wait = f["wait"]
            for cut in (0.3, 0.5, 0.7):
                p = pred["full"][:, 1]
                j = np.flatnonzero(p >= cut)
                if not len(j):
                    continue
                j = j[np.lexsort((-p[j], tick[j], r[j]))]
                group = j[np.unique(r[j], return_index=True)[1]]
                hit = group[y[group, 1] > 0]
                rows.append(
                    dict(
                        panel="call",
                        scope="all",
                        split=split,
                        design="full",
                        cut=cut,
                        n=len(group),
                        hits=len(hit),
                        forecast=p[group].mean(),
                        lead=np.median(wait[hit]),
                        early=(wait[hit] >= 64).sum(),
                        possible=len(a["ids"]),
                    )
                )
                if split == "strict" and cut == 0.5:
                    for sel in (hit, group[y[group, 1] == 0]):
                        for j in sel[:2]:
                            print(
                                d.iloc[r[j]][["demo", "round"]].tolist(),
                                tick[j],
                                p[j],
                                wait[j],
                                b["has"][j],
                                b["zone"][j],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepurseplant.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
