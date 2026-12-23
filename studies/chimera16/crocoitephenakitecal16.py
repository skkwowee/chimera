"""Decompose changes at each scoring clock. Scopes are descriptive."""

import numpy as np
import pandas as pd
from crocoitephenakitescore16 import FIT, NET, OUT, PRICE, STATE, development, predictions, sample, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(STATE) as a, np.load(FIT) as f, np.load(PRICE) as b, np.load(NET) as n:
        s = a["s"]
        q, j = np.where(a["ok"])
        y = a["y"][q]
        hp = a["hp"]
        dead = (hp[q, j + 1] == 0) & (hp[q, 0] > 0)
        nonlethal = ((hp[q, j + 1] != hp[q, 0]) & (hp[q, j + 1] > 0)).any(1)
        fell = dead.any(1)
        scopes = dict(
            all=q >= 0,
            only_damage=~fell & nonlethal,
            only_deaths=fell & ~nonlethal,
            both=fell & nonlethal,
            quiet=~fell & ~nonlethal,
            even_exchange=fell & (dead[:, :5].sum(1) == dead[:, 5:].sum(1)),
        )
        groups = units(dict(r=z["r"][s]), q, scopes)
        for split in ("strict", "teams", "maps"):
            pp = predictions(a, f, b, n, split)
            pr = {k: pp[k][q, j] for k in ("one", "stale", "live", "fresh", "counts", "aim")}
            before = len(rows)
            score(rows, d, groups, split, "damage", {k: (p - y)[:, None] ** 2 for k, p in pr.items()}, ["win"], "one")
            for r in rows[before:]:
                sel = scopes[r["scope"]]
                w = 1 / np.bincount(q[sel])[q[sel]]
                w /= w.sum()
                for field, name in (("left", r["design"].split("_vs_")[0]), ("right", "one")):
                    p = pr[name][sel]
                    err = w * (p - y[sel])
                    r[field + "_bias"] = err.sum()
                    r[field + "_ece10"] = np.abs(np.bincount(np.minimum((10 * p).astype(int), 9), weights=err)).sum()
    pd.DataFrame(rows).to_csv(OUT / "crocoitephenakitecal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
