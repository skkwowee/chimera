"""First forecast of an opening encounter. These estimates rely on
spectator geometry. Never direct a player toward a hidden opponent."""

import numpy as np
import pandas as pd
from crocoiteopalpeek16 import FILE, RAY, development, edges, sample
from crocoitepinchscore16 import OUT, project, score, truth, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(RAY) as rays:
        s = f["s"]
        np.testing.assert_array_equal(rays["s"], s)
        p, w = edges()
        view = z["view"][s, 7][:, p, w]
        out = rays["out"][:, p, w]
        ahead = out[:, :, 0].any(2)
        back = out[:, :, 1].any(2)
        opens = ~view & ahead
        only = opens & ~back
        no = view.sum(1) == 0
        ids, r = np.unique(z["r"][s], return_inverse=True)
        tick = z["t"][s] + 32
        idx = np.arange(len(s))
        y = truth(f)
        lag = f["lag"]
        edge = y["edge"][:, :50]
        plan = units(
            dict(r=ids),
            r,
            dict(all=s >= 0, hidden=no, opening=opens.any(1), unique=only.any(1), isolated=no & only.any(1)),
        )
        actual = (edge * opens).sum(1)
        unique = (edge * only).sum(1)
        print(len(ids), opens.sum(), opens.any(1).sum(), only.any(1).sum(), actual.sum(), unique.sum(), flush=True)
        for split in ("strict", "teams", "maps"):
            costs = {}
            for mode in ("zero", "reverse", "both", "split"):
                raw = f[split + "_" + mode].astype(float)
                pred = project(raw, f["feed"])
                prob = pred["edge"][:, :50]
                mass = (prob * opens).sum(1)
                one = (prob * only).sum(1)
                costs[mode] = np.c_[
                    ((pred["edge"] - y["edge"]) ** 2).sum(1),
                    (mass - actual) ** 2,
                    (one - unique) ** 2,
                    (pred["fast"] - y["fast"]) ** 2,
                ]
                if mode != "both":
                    continue
                pick = (prob * opens).argmax(1)
                for label, v, hit in (
                    ("opens", mass, actual),
                    ("exact", prob[idx, pick] * opens[idx, pick], edge[idx, pick] * opens[idx, pick]),
                    ("fast", pred["fast"], y["fast"]),
                ):
                    for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                        j = np.flatnonzero(v >= cut)
                        if not len(j):
                            continue
                        j = j[np.lexsort((tick[j], r[j]))]
                        group = j[np.unique(r[j], return_index=True)[1]]
                        ok = group[hit[group] > 0]
                        miss = group[hit[group] == 0]
                        if not len(ok):
                            continue
                        rows.append(
                            dict(
                                panel="call",
                                scope="all",
                                split=split,
                                endpoint=label,
                                cut=cut,
                                n=len(group),
                                hits=len(ok),
                                possible=len(ids),
                                expected=v[group].mean(),
                                observed=len(ok) / len(group),
                                lead=np.median(lag[ok]),
                                early=(lag[ok] > 32).sum(),
                            )
                        )
                        if split == "strict" and label == "exact" and cut == 0.2:
                            for take in (ok[lag[ok] > 32], miss):
                                for j in take[:3]:
                                    print(
                                        d.iloc[ids[r[j]]][["demo", "round"]].tolist(),
                                        tick[j],
                                        p[pick[j]],
                                        w[pick[j]],
                                        v[j],
                                        hit[j],
                                        lag[j],
                                        f["firstedge"][j],
                                    )
            score(rows, d, plan, split, "peek", costs, ["edge", "opens", "unique", "fast"], "both")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteopalreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
