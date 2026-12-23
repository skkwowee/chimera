"""Earliest pre-event spectator bookmarks, including simultaneous and ambiguous returns."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcbranch16 import ROLE
from crocoiteeuclaseemberhazard16 import drift
from crocoiteeuclasefoamtime16 import OUT, ember
from crocoiteeuclaseinletchoice16 import SPLITS, G, V, load, store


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
            for name in ("glint", "hinge", "turn", "old", "wrong"):
                key = split + "_" + name + "_"
                law = net[key + "law"]
                for kind, risk, yes, cuts in (
                    ("repeat", law[:, [4, 8]].sum(1), ROLE[a, j, 1] & (u < 193), (0.04, 0.06, 0.08, 0.1, 0.15)),
                    ("trade", law[:, [3, 7]].sum(1), ROLE[a, j, 0] & (u < 193), (0.04, 0.06, 0.08, 0.1, 0.15)),
                ):
                    for cut in cuts:
                        q = np.flatnonzero(eligible & (risk >= cut))
                        q = q[np.lexsort((ticks[q], ids[q]))]
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        if not len(q):
                            continue
                        valid = q[keep[q]]
                        hit = valid[yes[valid]]
                        lead = u[hit] / 64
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
                                timely=(t[hit] > 32).sum(),
                                gap=np.median((u[hit] - t[hit]) / 64) if len(hit) else np.nan,
                            )
                        )
                        if name == "turn" and split == "strict" and (kind, cut) in [("repeat", 0.1), ("trade", 0.1)]:
                            for subset in (hit, valid[~yes[valid]]):
                                for i in subset[:5]:
                                    print(
                                        kind,
                                        ids[i],
                                        ticks[i],
                                        round(risk[i], 3),
                                        t[i],
                                        u[i],
                                        (int(G[a[i]]), int(V[a[i]])) if t[i] < 193 else "-",
                                        (int(G[j[i]]), int(V[j[i]])) if u[i] < 193 else "-",
                                        keep[i],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseinletalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
