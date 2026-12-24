"""One spectator warning of unbalanced casualties per round, before any outcome is revealed."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, path, read
from crocoiteeuclasewanelaw16 import OUT, S, losses


def main():
    b, d, src, n, f = data()
    z = read("bridge", path)
    direct = read("direct", path)
    obs = losses(f, 128)
    r = n["r"]
    t = n["tick"]
    rows = []
    for k, _, _ in folds(b, src):
        for tag, x in [("diagonal", z[k + "diagonal"]), ("cant", z[k + "cant"]), ("corner", direct[k + "corner"])]:
            probs = np.c_[x[:, S[:, 0] > S[:, 1]].sum(1), x[:, S[:, 0] < S[:, 1]].sum(1)]
            conf = probs.max(1)
            choice = probs.argmax(1)
            for cut in [0.35, 0.45, 0.55, 0.65, 0.75]:
                take = np.flatnonzero((conf >= cut) & (f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1))
                order = take[np.lexsort((t[take], r[take]))]
                ids = order[np.unique(r[order], return_index=True)[1]]
                if len(ids) < 10:
                    continue
                correct = obs[ids, choice[ids]] > obs[ids, 1 - choice[ids]]
                ok = ids[correct]
                delay = np.where(f["live"][ok], f["delay"][ok], 9999).min(1)
                ser, g = np.unique(d.series.to_numpy()[r[ids]], return_inverse=True)
                w = np.random.default_rng(44).multinomial(len(ser), np.ones(len(ser)) / len(ser), size=2500)
                lo, hi = np.quantile(w @ np.bincount(g, correct) / (w @ np.bincount(g)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        calls=len(ids),
                        correct=len(ok),
                        false=len(ids) - len(ok),
                        expected=conf[ids].mean(),
                        observed=correct.mean(),
                        lo=lo,
                        hi=hi,
                        median=np.median(delay) / 64 if len(ok) else np.nan,
                        second=sum(delay >= 64),
                    )
                )
                if k == "strict_" and tag == "diagonal" and cut == 0.45:
                    for group in [ok, ids[~correct]]:
                        for h in group[np.argsort(-conf[group])[:2]]:
                            print(
                                r[h],
                                t[h],
                                choice[h],
                                conf[h],
                                obs[h],
                                np.where(f["live"][h], f["delay"][h], 9999).min(),
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlesalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
