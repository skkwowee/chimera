"""Among two or more hidden allies, does the forecast identify who hits?
Select candidates before inspecting outcomes. Ties use stable slot order."""

import numpy as np
import pandas as pd
from crocoitepivotnet16 import degrees
from crocoitepivotscore16 import curves, m, score
from crocoitepivottransfer16 import FILE, at, development, opening, prepare, responses, sample


def main():
    z = sample()
    d = development()[0]
    b, r, u, _ = prepare(z)
    q = opening(z)[0][r]
    i = b["i"][r]
    j = b["j"][r]
    hit, clean, protect, trade, death = responses(z, b, r, u)
    y = np.isfinite(hit)
    n = len(b["r"])
    a = at(z, 16)
    dist = np.linalg.norm(a[q, u, :3] - a[q, i, :3], axis=1)
    ally = np.linalg.norm(a[q, u, :3] - a[q, j, :3], axis=1)
    angle = degrees(a)[q, u, i]
    num = np.bincount(r, minlength=n)
    minimum = np.full(n, np.inf)
    np.minimum.at(minimum, r, hit)
    many = np.flatnonzero(num >= 2)
    sub = {"multi": (b["r"][many], lambda v: v)}
    rows = []
    with np.load(FILE) as f:
        for split in ("strict", "teams", "maps"):
            bank = curves(f, b, split)
            choices = {k: bank[k] for k in ("full", "sequence", "wrong", "stale", "hidden", "opening")}
            choices.update(near=-dist, victim=-ally, angle=-angle)
            outcomes = {}
            for k, p in choices.items():
                order = np.lexsort((u, -p, r))
                best = np.zeros(n, int)
                first = order[np.unique(r[order], return_index=True)[1]]
                best[r[first]] = first
                pick = best[many]
                v = np.c_[
                    y[pick],
                    y[pick] & (hit[pick] == minimum[many]),
                    protect[pick],
                    trade[pick],
                    y[pick] & (hit[pick] >= 80),
                ]
                outcomes[k] = 1 - v.astype(float)
                rows.append(
                    dict(
                        panel="top",
                        split=split,
                        scope="multi",
                        design=k,
                        n=len(many),
                        possible=np.isfinite(minimum[many]).sum(),
                        hits=v[:, 0].sum(),
                        first=v[:, 1].sum(),
                        clean=clean[pick].sum(),
                        trade=v[:, 3].sum(),
                        lead=np.median(hit[pick[y[pick]]] - 16) / 64,
                    )
                )
            score(rows, d, sub, split, "miss", outcomes, ["hit", "first", "protect", "trade", "late"], "sequence")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
