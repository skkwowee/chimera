"""Can a nearby ally get a sampled line before the victim dies?
Separate full line, aim within 20 degrees without flash and reply."""

import numpy as np
import pandas as pd
from crocoitepivotnet16 import degrees
from crocoitepivotscore16 import fit, m, score, units
from crocoitewhonet16 import at, development, g, layout, sample
from crocoitewhospace16 import geometry
from crocoitewhowindow16 import FILE as WINDOW


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    make, _, _ = geometry(z, w, slot, pos, group, xx)
    with np.load(WINDOW) as f:
        first = f["first"]
        before = f["before"]
        np.testing.assert_array_equal(w, f["w"])
    aim = np.zeros(len(w), bool)
    for h in (32, 48, 64, 80):
        a = at(z, h)
        aim |= (before == h) & (degrees(a)[w, slot, z["i"][w]] < 20) & (a[w, slot, 14] <= 0)
    y = np.c_[first <= 80, before <= 80, aim].astype(float)
    scopes = units(b, r, dict(all=u >= 0, ct=u >= 5, t=u < 5))
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        # Sample the hidden cohort for training as well as evaluation.
        keep = masks["hidden"]
        select = np.searchsorted(np.flatnonzero(keep), take)
        cv = tr[:, w[keep]], te[:, w[keep]]
        loss = {}
        for mode in ("full", "zero", "swap", "clear", "still", "reverse", "space"):
            x = make(mode)[keep]
            p = np.column_stack([fit(x, v, cv)[select] for v in y[keep].T])
            loss[mode] = (p - y[take]) ** 2
            if mode == "full":
                order = np.lexsort((u, -p[:, 1], r))
                best = order[np.unique(r[order], return_index=True)[1]]
                for cut in (0.1, 0.2, 0.3, 0.4):
                    pick = best[p[best, 1] >= cut]
                    if len(pick):
                        sel = take[pick]
                        good = sel[before[sel] <= 80]
                        rows.append(
                            dict(
                                panel="call",
                                split=split,
                                scope="opening",
                                design=mode,
                                cut=cut,
                                n=len(pick),
                                hits=len(good),
                                forecast=p[pick, 1].mean(),
                                aim=aim[sel].sum(),
                                lead=np.median(before[good] - 16) / 64 if len(good) else np.nan,
                            )
                        )
        score(rows, d, scopes, split, "line", loss, ["line", "before", "aim"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhosave.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
