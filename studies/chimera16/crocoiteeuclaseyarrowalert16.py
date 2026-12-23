"""First qualifying spectator replay call per round. No future pair or clock used for selection."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import baseline
from crocoiteeuclasexylemdata16 import G
from crocoiteeuclasexylemsequence16 import OUT, SPLITS, V, anchor, law, load, old, path, store, truth, wake
from crocoiteeuclaseyarrowtime16 import bins, estimates
from crocoiteeuclaseyarrowtime16 import store as local


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 32
    label, times, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
        shooter = f["killer"]
    with np.load(store("data")) as f:
        row, col = np.where(f["mask"])
        y = f["y"]
    total = len(np.unique(ids[keep]))
    rows = []
    with (
        np.load(local("net")) as net,
        np.load(store("race")) as race,
        np.load(store("branch")) as branch,
        np.load(store("pair")) as pair,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
    ):
        for split in SPLITS:
            _, prior = baseline(g[split] * 1.025, 32)
            p, _ = anchor(prior, duel, split)
            chance, _, first = estimates(split, p, pair, race, net)
            m = first * chance
            winner = m.argmax(1)
            u = np.arange(len(ids))
            target = np.isin(label, [3, 7])
            calls = dict(
                pair=(m.max(1), y[u, winner], 0),
                returning=((m * (shooter[:, None] == V)).sum(1), (y & (shooter[:, None] == V)).any(1), 0),
            )
            early = bins(m, row, col, branch, split, 1, "help")
            for key, prob, timing in (("early", early, times[:, 0] <= 64), ("late", m - early, times[:, 0] > 64)):
                calls[key] = (prob.max(1), y[u, prob.argmax(1)] & timing, 0)
            for tag in ("help", "sound"):
                lawp = law(row, col, len(ids), m, branch[split + "_" + tag + "_branch"])
                calls["reply_" + tag] = (lawp[:, [3, 7]].sum(1), target, 1)
                calls["second_" + tag] = (lawp[:, 3:].sum(1), label >= 3, 1)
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
                    if split == "strict" and ((key == "pair" and cut == 0.5) or (key == "reply_help" and cut == 0.1)):
                        for a in (yes, false):
                            for i in a[:2]:
                                print(
                                    key,
                                    ids[i],
                                    ticks[i],
                                    round(prob[i], 4),
                                    G[winner[i]],
                                    V[winner[i]],
                                    hit[i],
                                    label[i],
                                    times[i, :2],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseyarrowalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
