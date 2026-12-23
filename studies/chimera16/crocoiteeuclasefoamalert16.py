"""Offline spectator bookmarks with no eligibility filter based on future ordering."""

import numpy as np
import pandas as pd
from crocoiteeuclaseemberhazard16 import drift
from crocoiteeuclasefoampath16 import SPLITS, ember, load, store
from crocoiteeuclasefoamtime16 import OUT


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 224
    with np.load(drift("clock")) as c:
        eligible = c["192_live"]
    with np.load(ember("pair")) as f:
        t, u = f["times"].T
        keep = f["keep"]
        a, b = f["labels"].T
    rows = []
    n = len(np.unique(ids[eligible]))
    with np.load(store("path")) as net:
        for split in SPLITS:
            for name in ("joint", "hazard", "half", "flat"):
                key = split + "_" + name + "_"
                bins = net[key + "bins"]
                for kind, risk, yes, lag, cuts in (
                    ("rapid", bins[:, 0], t <= 32, t, (0.2, 0.3, 0.4, 0.5, 0.6)),
                    ("setup", bins[:, 1:].sum(1), (t > 32) & (t < 193), t, (0.3, 0.4, 0.5, 0.6)),
                    ("chain", net[key + "law"][:, 3:].sum(1), u < 193, u, (0.1, 0.15, 0.2, 0.25, 0.3)),
                ):
                    for cut in cuts:
                        q = np.flatnonzero(eligible & (risk >= cut))
                        q = q[np.lexsort((ticks[q], ids[q]))]
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        if not len(q):
                            continue
                        hit = q[yes[q]]
                        lead = lag[hit] / 64
                        rows.append(
                            dict(
                                split=split,
                                mode=name,
                                kind=kind,
                                cut=cut,
                                total=n,
                                n=len(q),
                                hits=len(hit),
                                miss=len(q) - len(hit),
                                observed=len(hit) / len(q),
                                predicted=risk[q].mean(),
                                coverage=len(q) / n,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(t[hit] > 32).sum(),
                                ties=(~keep[q]).sum(),
                            )
                        )
                        if name == "joint" and split == "strict" and (kind, cut) in [("setup", 0.4), ("chain", 0.2)]:
                            for subset in (hit, q[~yes[q]]):
                                for i in subset[:5]:
                                    print(
                                        kind,
                                        ids[i],
                                        ticks[i],
                                        round(risk[i], 3),
                                        t[i],
                                        u[i],
                                        a[i] if t[i] < 193 else "-",
                                        b[i] if u[i] < 193 else "-",
                                        keep[i],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefoamalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
