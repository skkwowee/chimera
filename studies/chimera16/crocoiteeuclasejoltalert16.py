"""Earliest pre-event spectator bookmarks, including simultaneous and ambiguous returns."""

import numpy as np
import pandas as pd
from crocoiteeuclaseemberhazard16 import drift
from crocoiteeuclasefoamtime16 import OUT, ember
from crocoiteeuclasejoltside16 import SPLITS, G, V, load, store


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 224
    with np.load(drift("clock")) as c:
        eligible = c["192_live"]
    with np.load(ember("pair")) as f:
        t, u = f["times"].T
        keep = f["keep"]
        a, j = f["labels"].T
    rows = []
    n = len(np.unique(ids[eligible]))
    with np.load(store("roll")) as net:
        for split in SPLITS:
            for name in ("inlet", "guard_roundHalf", "guard_single", "link_round"):
                key = split + "_" + name + "_"
                first = net[key + "first"]
                tside = first[:, 25:].sum(1)
                ct = first[:, :25].sum(1)
                for kind, risk, yes in (("side", np.maximum(tside, ct), (t <= 192) & ((a >= 25) == (tside > ct))),):
                    for cut in (0.3, 0.4, 0.5, 0.6):
                        q = np.flatnonzero(eligible & (risk >= cut))
                        q = q[np.lexsort((ticks[q], ids[q]))]
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        if not len(q):
                            continue
                        valid = q[keep[q]]
                        hit = valid[yes[valid]]
                        lead = t[hit] / 64
                        rows.append(
                            dict(
                                split=split,
                                mode=name,
                                kind=kind,
                                cut=cut,
                                total=n,
                                n=len(q),
                                hits=len(hit),
                                miss=len(valid) - len(hit),
                                unknown=len(q) - len(valid),
                                observed=len(hit) / len(valid) if len(valid) else np.nan,
                                predicted=risk[valid].mean() if len(valid) else np.nan,
                                coverage=len(q) / n,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(t[hit] >= 32).sum(),
                            )
                        )
                        if name == "guard_roundHalf" and split == "strict" and cut == 0.5:
                            for subset in (hit, valid[~yes[valid]]):
                                for i in subset[:5]:
                                    print(
                                        kind,
                                        tside[i] > ct[i],
                                        ids[i],
                                        ticks[i],
                                        round(risk[i], 3),
                                        t[i],
                                        u[i],
                                        (int(G[a[i]]), int(V[a[i]])) if t[i] < 193 else "-",
                                        (int(G[j[i]]), int(V[j[i]])) if u[i] < 193 else "-",
                                        keep[i],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejoltalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
