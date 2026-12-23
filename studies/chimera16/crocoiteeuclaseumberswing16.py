"""First large model revision per round. Wrong-side outcomes and retrospective examples."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteeuclaseumberprice16 import (
    OUT,
    SPLITS,
    TAIL,
    dest,
    file,
    integrate,
    load,
    local,
    old,
    path,
    refs,
    shift,
    spread,
    variants,
)
from crocoiteeuclaseumberwho16 import reweight


def main():
    b, z, _, _ = load()
    s = b["s"]
    y = b["win"]
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(dest("cond")) as cond,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            h = 32
            k = f"{split}_{h}_"
            keep, prior, t, base, health, _, chosen = refs(
                b, a, split, h, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            total = len(np.unique(z["r"][s[keep]]))
            scores = dict(sable=chosen)
            for key, net in (("fresh", f), ("conditional", cond)):
                ratio = net[k + "32_dosemotion"] / net[k + "0_dosemotion"].clip(1e-12)
                v = reweight(prior, ratio, 1)
                side = dict(variants(prior, v, a["live"]))["side"]
                scores[key] = shift(health, integrate(t, side), integrate(t, prior), 1)
            for name, p in scores.items():
                for tag, mask in dict(
                    all=keep, flip=keep & ((p > 0.5) != (base > 0.5)), clean=keep & ~a["32_damage"].any(1)
                ).items():
                    for cut in (0.02, 0.05, 0.10):
                        u = first(z, s, h, b["killer"], np.abs(p - base), mask, cut)
                        if not len(u):
                            continue
                        hit = (p[u] > 0.5) == y[u]
                        better = np.abs(p[u] - y[u]) < np.abs(base[u] - y[u])
                        rows.append(
                            dict(
                                split=split,
                                design=name,
                                scope=tag,
                                cut=cut,
                                total=total,
                                n=len(u),
                                correct=hit.sum(),
                                improved=better.sum(),
                                confidence=np.maximum(p[u], 1 - p[u]).mean(),
                                original=np.mean((base[u] - y[u]) ** 2),
                                updated=np.mean((p[u] - y[u]) ** 2),
                            )
                        )
                        if name == "fresh" and tag == "flip" and split == "strict" and cut == 0.05:
                            for ok in (hit, ~hit):
                                for j in u[ok][:2]:
                                    print(
                                        z["r"][s[j]],
                                        z["t"][s[j]] + h,
                                        base[j],
                                        health[j],
                                        p[j],
                                        y[j],
                                        np.flatnonzero(a["32_damage"][j]),
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumberswing.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
