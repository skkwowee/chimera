"""Test exact return sequences on every directed pair, including quiet boards."""

import numpy as np
import pandas as pd
from crocoitecostchain16 import FILE
from crocoitecosttrade16 import EDGE, OUT, TEN, development, earliest, g, pair, sample, score, timing, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(TEN) as b, np.load(EDGE) as e, np.load(FILE) as f:
        q, w, p, make = pair(b, e)
        for name in ("s", "w", "p"):
            np.testing.assert_array_equal(e[name], f[name])
        s, i, j = b["s"], b["i"], b["j"]
        init = earliest(z, s, np.full_like(s, 32), i, j, s >= 0)
        s = s[q]
        y = f["y"].astype(float)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        at, back = timing(z, s, w, p)
        plan = units(dict(r=ids), r, dict(all=q >= 0, first=init[q]))
        dead = y[:, 1] > 0
        actual = units(dict(r=ids), r, dict(death=dead))
        tick = z["t"][s] + 32
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            a = make(split, "full")
            old = e[split + "_full"]
            lookup = np.zeros((*b["live"].shape, 10))
            lookup[q, w, p] = old[:, 7]
            risk = (old[:, 8] + lookup[q, p, w]) / 2
            cond = {
                k: f[split + "_" + k].astype(float) for k in ("full", "wrong", "static", "mute") if split + "_" + k in f
            }
            direct = f[split + "_direct"].astype(float)
            score(
                rows,
                d,
                actual,
                split,
                "conditional",
                {k: (v - y[:, [0, 2, 3, 4]]) ** 2 for k, v in cond.items()},
                ["trade", "early", "quick", "late_death"],
                "full",
            )
            target = y[:, [0, 2, 3]]
            joint = {k: v[:, :3] * risk[:, None] for k, v in cond.items()}
            joint.update(direct=direct[:, [0, 2, 3]], swaprisk=cond["full"][:, :3] * direct[:, 1, None])
            score(
                rows,
                d,
                plan,
                split,
                "link",
                {k: (v - target) ** 2 for k, v in joint.items()},
                ["trade", "early", "quick"],
                "full",
            )
            prob = {k: v[:, 0] for k, v in joint.items()}
            prob.update(
                product=a["product"], mix=a["mix"], reverse=a["reverse"], mean=(prob["full"] + a["product"]) / 2
            )
            score(
                rows,
                d,
                plan,
                split,
                "trade",
                {k: ((v - target[:, 0]) ** 2)[:, None] for k, v in prob.items()},
                ["trade"],
                "full",
            )
            for name, v in dict(
                full=prob["full"],
                early=joint["full"][:, 1],
                direct=prob["direct"],
                product=a["product"],
                mean=prob["mean"],
            ).items():
                for cut in (0.025, 0.05, 0.1, 0.15, 0.2, 0.3):
                    u = np.flatnonzero(v >= cut)
                    order = u[np.lexsort((p[u], w[u], s[u], -v[u], tick[u], r[u]))]
                    first = order[np.unique(r[order], return_index=True)[1]]
                    if not len(first):
                        continue
                    hit = first[y[first, 0] > 0]
                    death = first[dead[first]]
                    rows.append(
                        dict(
                            panel="calls",
                            scope="all",
                            design=name,
                            split=split,
                            n=len(first),
                            possible=len(ids),
                            cut=cut,
                            forecast=v[first].mean(),
                            hits=len(hit),
                            death=len(death),
                            early=(at[hit] >= 16).sum(),
                            lead=np.median(at[hit]) if len(hit) else np.nan,
                            gap=np.median(back[hit] - at[hit]) if len(hit) else np.nan,
                        )
                    )
                    if cut == 0.1 and name == "early" and split == "strict":
                        for group in (hit[at[hit] >= 16], death[y[death, 0] == 0], first[~dead[first]]):
                            for t in group[:2]:
                                print(
                                    d.iloc[ids[r[t]]][["demo", "round"]].tolist(),
                                    tick[t],
                                    w[t],
                                    p[t],
                                    v[t],
                                    at[t],
                                    back[t],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecosttest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
