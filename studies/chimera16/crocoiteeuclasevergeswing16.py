"""Check probability movements and switches of favorite on the first clock crossing."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteeuclasevergescore16 import OUT, SPLITS, learned, load, store


def main():
    b, z, _, _ = load()
    rows = []
    s = b["s"]
    y = b["win"]
    with np.load(store("gate")) as g, np.load(store("fit")) as f:
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                p = learned(f, g, k)
                a = p["base"]
                keep = g[k + "keep"]
                total = len(np.unique(z["r"][s[keep]]))
                for tag in (
                    "full",
                    "aligned",
                    "hard",
                    "linear",
                    "dosemotion_nonlinear20",
                    "dosemotion_direct20",
                    "dosemotion_fresh10",
                ):
                    v = p[tag]
                    for cut in (0.02, 0.05, 0.1):
                        for scope, mask in dict(
                            all=keep, flip=keep & ((a > 0.5) != (v > 0.5)), active=keep & (g[k + "mass"] >= 0.25)
                        ).items():
                            u = first(z, s, h, b["killer"], abs(v - a), mask, cut)
                            if not len(u):
                                continue
                            good = (v[u] > 0.5) == y[u]
                            better = abs(v[u] - y[u]) < abs(a[u] - y[u])
                            lag = z["remaining"][s[u]] - h
                            rows.append(
                                dict(
                                    split=split,
                                    h=h,
                                    name=tag,
                                    cut=cut,
                                    scope=scope,
                                    total=total,
                                    n=len(u),
                                    correct=good.sum(),
                                    wrong=(~good).sum(),
                                    improved=better.sum(),
                                    coverage=len(u) / total,
                                    observed=good.mean(),
                                    predicted=np.maximum(v[u], 1 - v[u]).mean(),
                                    seconds=np.median(lag) / 64,
                                    old=((a[u] - y[u]) ** 2).mean(),
                                    updated=((v[u] - y[u]) ** 2).mean(),
                                )
                            )
                            if h == 32 and scope == "flip" and split == "strict" and cut == 0.05 and tag == "aligned":
                                for correct in (good, ~good):
                                    for j in u[correct][:2]:
                                        print(
                                            z["r"][s[j]],
                                            z["t"][s[j]] + h,
                                            a[j],
                                            v[j],
                                            p["full"][j],
                                            y[j],
                                            (z["remaining"][s[j]] - h) / 64,
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevergeswing.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
