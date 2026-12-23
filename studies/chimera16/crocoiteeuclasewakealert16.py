"""One spectator bookmark per round. Select the strongest candidate at the first qualifying kill."""

import numpy as np
import pandas as pd
from crocoiteeuclaseumberprice16 import OUT
from crocoiteeuclasewakeopen16 import SPLITS, load, store


def main():
    b, z, _, _ = load()
    rows = []
    with np.load(store("open")) as f, np.load(store("curve")) as g:
        i, j, k = f["i"], f["j"], f["k"]
        r = z["r"][b["s"]][i]
        t = z["t"][b["s"]][i] + 16
        total = len(np.unique(r))
        for split in SPLITS:
            for name in ("aim", "motion", "fixed", "dynamic", "activity"):
                p = (f if name in ("aim", "motion") else g)[split + "_" + name]
                for mode, col in (("open", 0), ("cone", 1), ("duel", 2)):
                    rank = np.lexsort((k, j, -p[:, col], t, r))
                    for cut in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                        u = rank[p[rank, col] >= cut]
                        if not len(u):
                            continue
                        u = u[np.unique(r[u], return_index=True)[1]]
                        y = f["y"][u, col]
                        hits = int(y.sum())
                        first = f["first"][u]
                        rows.append(
                            dict(
                                split=split,
                                name=name,
                                mode=mode,
                                cut=cut,
                                total=total,
                                n=len(u),
                                hits=hits,
                                miss=len(u) - hits,
                                coverage=len(u) / total,
                                predicted=p[u, col].mean(),
                                observed=y.mean(),
                                opened=(first > 0).sum(),
                                early=(first == 24).sum(),
                                duel=f["y"][u, 2].sum(),
                                cone=f["y"][u, 1].sum(),
                            )
                        )
                        if split == "strict" and name == "dynamic" and mode == "open" and cut in (0.2, 0.3, 0.4):
                            for flag in (True, False):
                                for q in u[(first > 0) == flag][:2]:
                                    print(cut, r[q], t[q], j[q], k[q], p[q], f["y"][q], f["first"][q])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewakealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
