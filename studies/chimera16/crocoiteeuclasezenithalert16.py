"""Compare immediate and delayed exact pair calls using one replay bookmark per round."""

import numpy as np
import pandas as pd
from crocoiteeuclasezenithnet16 import store
from crocoiteeuclasezenithsequence16 import curves
from crocoiteeuclasezephyrscore16 import cumulative
from crocoiteeuclasezephyrsequence16 import OUT, SPLITS, load, path, timeline
from crocoiteeuclasezephyrsequence16 import store as prior


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]]
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"]
    rows = []
    with (
        np.load(prior("net")) as net,
        np.load(prior("early")) as earlier,
        np.load(store("precision")) as bank,
        np.load(store("net")) as full,
    ):
        for split in SPLITS:
            pred = timeline(net, split, a)
            pred["early"] = list(cumulative(earlier, split, "cue", (32, 64, 96, 128)))
            pred["advance"] = [q * full[split + "_move_128"] / pred["early"][-1].clip(1e-12) for q in pred["early"]]
            pred.update(dict(curves(pred, bank, split)))
            for tag in ("early", "advance", "clock", "now", "react", "forward", "now_fixed", "speed"):
                age = 16 if tag in ("early", "advance") else 32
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
                            tag in ("now", "react", "advance")
                            and split == "strict"
                            and ((key == "late" and cut == 0.2) or (key == "immediate" and cut == 0.4))
                        ):
                            for index in (hit, q[~yes[q]]):
                                for u in index[:2]:
                                    print(tag, key, ids[u], ticks[u] + age, prob[u], yes[u], a["lag"][u])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezenithalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
