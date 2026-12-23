"""Forecast imminent and delayed gun pairs at 500 ms without selecting on survival."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import baseline
from crocoiteeuclasexylemsequence16 import OUT, SPLITS, anchor, load, old, path, store, truth, wake


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 32
    label, times, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    with np.load(store("data")) as f:
        row, col = np.where(f["mask"])
        y = f["y"]
    total = len(np.unique(ids[keep]))
    rows = []
    with (
        np.load(store("branch")) as branch,
        np.load(store("pair")) as pair,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
    ):
        for split in SPLITS:
            _, prior = baseline(g[split] * 1.025, 32)
            p, _ = anchor(prior, duel, split)
            m = pair[split + "_32_help"] * p.sum(1, keepdims=True)
            u = np.arange(len(ids))
            calls = {}
            for tag in ("help", "wrong", "roster"):
                early = np.zeros_like(m)
                early[row, col] = m[row, col] * branch[split + "_" + tag + "_time"][:, 0]
                for labelname, pred, mask in (
                    ("early", early, times[:, 0] <= 64),
                    ("late", m - early, times[:, 0] > 64),
                ):
                    index = pred.argmax(1)
                    calls[labelname + "_" + tag] = (pred.max(1), y[u, index] & mask, 0)
            for key, (prob, hit, h) in calls.items():
                rank = np.lexsort((b["killer"], ticks, ids))
                for cut in (0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6):
                    q = rank[keep[rank] & (prob[rank] >= cut)]
                    if not len(q):
                        continue
                    q = q[np.unique(ids[q], return_index=True)[1]]
                    yes = q[hit[q]]
                    false = q[~hit[q]]
                    lead = (times[yes, h] - 32) / 64
                    rows.append(
                        dict(
                            split=split,
                            mode=key,
                            cut=cut,
                            n=len(q),
                            total=total,
                            hits=len(yes),
                            miss=len(false),
                            coverage=len(q) / total,
                            predicted=prob[q].mean(),
                            observed=len(yes) / len(q),
                            median=np.median(lead) if len(yes) else np.nan,
                            timely=(lead >= 0.5).sum(),
                            quiet=(label[q] == 0).sum(),
                        )
                    )
                    if split == "strict" and (
                        (key == "early_help" and cut == 0.4) or (key == "late_help" and cut == 0.1)
                    ):
                        for a in (yes, false):
                            for i in a[:2]:
                                print(key, ids[i], ticks[i], round(prob[i], 4), hit[i], label[i], times[i, :2])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasexylemtimed.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
