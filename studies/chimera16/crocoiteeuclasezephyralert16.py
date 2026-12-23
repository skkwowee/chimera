"""Compare immediate and delayed exact pair calls using one replay bookmark per round."""

import numpy as np
import pandas as pd
from crocoiteeuclasezephyrscore16 import cumulative
from crocoiteeuclasezephyrsequence16 import OUT, SPLITS, load, path, store, timeline


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]]
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"]
    rows = []
    with np.load(store("net")) as net, np.load(store("early")) as earlier:
        for split in SPLITS:
            pred = timeline(net, split, a)
            pred["early"] = list(cumulative(earlier, split, "cue", (32, 64, 96, 128)))
            for tag in ("early", "old", "clock", "race"):
                age = 16 if tag == "early" else 32
                keep = a[str(age) + "_valid"] & a["ok"]
                total = np.unique(ids[keep]).size
                rank = np.lexsort((b["killer"], ticks, ids))
                first = pred[tag][-3]
                last = pred[tag][-1]
                for key, m, valid in (
                    ("immediate", first, a["lag"] <= 64),
                    ("late", last - first, a["lag"] > 64),
                    ("any", last, keep),
                ):
                    prob = m.max(1)
                    yes = y[np.arange(len(y)), m.argmax(1)] & valid
                    for cut in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6):
                        q = rank[keep[rank] & (prob[rank] >= cut)]
                        if not len(q):
                            continue
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        hit = q[yes[q]]
                        lead = (a["lag"][hit] - age) / 64
                        rows.append(
                            dict(
                                split=split,
                                tag=tag,
                                mode=key,
                                cut=cut,
                                total=total,
                                n=len(q),
                                hits=len(hit),
                                miss=len(q) - len(hit),
                                observed=len(hit) / len(q),
                                predicted=prob[q].mean(),
                                coverage=len(q) / total,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(lead >= 0.5).sum(),
                            )
                        )
                        if (
                            tag == "clock"
                            and split == "strict"
                            and ((key == "late" and cut == 0.2) or (key == "immediate" and cut == 0.4))
                        ):
                            for index in (hit, q[~yes[q]]):
                                for u in index[:2]:
                                    print(key, ids[u], ticks[u] + age, prob[u], yes[u], a["lag"][u])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyralert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
