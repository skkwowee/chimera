"""Bookmark specific second casualties and gun pairs for spectator replay review."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import OUT
from crocoiteeuclasebowlaw16 import SPLITS, load, path, store
from crocoiteeuclasebowrelay16 import G, V, order


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 32
    rank = np.lexsort((b["killer"], ticks, ids))
    v, g, t, two, tie = order(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & ~tie
    total = len(np.unique(ids[keep]))
    rows = []
    with np.load(store("law")) as bank, np.load(store("expand")) as new, np.load(store("pool")) as pooled:
        for split in SPLITS:
            for tag in ("cue", "motion", "stale", "relay", "both", "partial", "late"):
                src = pooled if tag in ("partial", "late") else new if tag in ("relay", "both") else bank
                p = src[split + "_" + tag + "_second"]
                for mode, prob, truth in (
                    ("pair", p, v[:, 1] * 5 + g[:, 1] % 5),
                    ("victim", p @ np.eye(10)[V], v[:, 1]),
                    ("shooter", p @ np.eye(10)[G], g[:, 1]),
                ):
                    pred = prob.max(1)
                    who = prob.argmax(1)
                    yes = (who == truth) & two
                    for cut in (0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3):
                        q = rank[keep[rank] & (pred[rank] >= cut)]
                        if not len(q):
                            continue
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        hit = q[yes[q]]
                        lead = (t[hit, 1] - 32) / 64
                        early = (t[hit, 0] - 32) / 64
                        rows.append(
                            dict(
                                split=split,
                                tag=tag,
                                mode=mode,
                                cut=cut,
                                total=total,
                                n=len(q),
                                hits=len(hit),
                                miss=len(q) - len(hit),
                                other=two[q].sum() - len(hit),
                                observed=len(hit) / len(q),
                                predicted=pred[q].mean(),
                                coverage=len(q) / total,
                                first=np.median(early) if len(hit) else np.nan,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(early >= 0.5).sum(),
                            )
                        )
                        if split == "strict" and tag in ("stale", "partial") and mode == "pair" and cut == 0.1:
                            for index in (hit, q[two[q] & ~yes[q]], q[~two[q]]):
                                for u in index[:3]:
                                    print(
                                        mode,
                                        ids[u],
                                        ticks[u],
                                        pred[u],
                                        G[who[u]],
                                        V[who[u]],
                                        t[u, :2],
                                        g[u, :2],
                                        v[u, :2],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebowalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
