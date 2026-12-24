"""Spectator calls for named defusers and loss of unique route leaders."""

import numpy as np
import pandas as pd
from crocoiteeuclasesergefit16 import data, folds, panel, probs, read, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o, g, z, c, ix, deltas, _ = panel()
    t = read("tap", store)
    a = read("race", store)
    rows = []
    for k, _, _ in folds(b, o["src"][ix]):
        h = g["h"]
        v = g["b"]
        counts = o["live"][ix].reshape(-1, 2, 5).sum(2)
        top = (np.abs(deltas["current"][h, v, 1]) > 0.01) & (counts[h, v // 5] >= 2)
        for tag, q in [
            ("split", probs(k, c, z)["split"]),
            ("motion", z[k + "motion"][:, 2]),
            ("old", z[k + "old"][:, 2]),
            ("current", a[k + "current"][:, 0]),
            ("moving", a[k + "moving"][:, 0]),
        ]:
            tap = tag in ["current", "moving"]
            idx = a["h"] if tap else h
            person = a["j"] if tap else v
            key = idx * 10 + person
            first = np.unique(key, return_index=True)[1]
            prob = np.bincount(key, q)[key[first]]
            truth = np.bincount(key, a["y"][:, 0] if tap else z["y"][:, 2])[key[first]] > 0
            event = idx[first]
            slot = person[first]
            r = o["r"][ix[event]]
            tick = o["tick"][ix[event]]
            eligible = o["core"][ix[event]] & (True if tap else top[first])
            lead = t["dt"][event] if tap else np.bincount(key, z["y"][:, 2] * g["kill"])[key[first]]
            for cut in [0.1, 0.2, 0.3, 0.4]:
                w = np.flatnonzero(eligible & (prob >= cut))
                order = w[np.lexsort((-prob[w], tick[w], r[w]))]
                selected = order[np.unique(r[order], return_index=True)[1]]
                if not len(selected):
                    continue
                hits = selected[truth[selected]]
                s, group = np.unique(d.series.to_numpy()[r[selected]], return_inverse=True)
                rng = np.random.default_rng(90)
                boot = rng.multinomial(len(s), np.ones(len(s)) / len(s), size=2500)
                lo, hi = np.quantile(
                    boot @ np.bincount(group, truth[selected]) / (boot @ np.bincount(group)), [0.025, 0.975]
                )
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        eligible=len(np.unique(r[eligible])),
                        possible=len(np.unique(r[eligible & truth])),
                        calls=len(selected),
                        hits=len(hits),
                        false=len(selected) - len(hits),
                        expected=prob[selected].mean(),
                        actual=truth[selected].mean(),
                        low=lo,
                        high=hi,
                        median=np.median(lead[hits]) / 64 if len(hits) else np.nan,
                        half=sum(lead[hits] >= 32),
                    )
                )
                if k == "strict_" and tag in ["split", "current"] and cut == 0.2:
                    for sub in [hits, selected[~truth[selected]]]:
                        for p in sub[np.argsort(-prob[sub])[:3]]:
                            print(tag, r[p], tick[p], slot[p], prob[p], truth[p], lead[p], t["slot"][event[p]])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesergebook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
