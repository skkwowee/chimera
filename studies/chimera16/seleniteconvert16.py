"""Selenite. Value the fifteen paths against direct development fits.

Compare the whole path to a training-only price without reply and
without count change. Independence keeps the same marginals and
drops only their forecast association. Compare the direct residual
win head with and without supervision of individual player events.
Cross-fit each map and team split from scratch. No future information
feeds a held prediction. Resample series keeping fits fixed.
"""

import numpy as np
import pandas as pd
from selenitepath16 import MAIN, OUT, SPLITS, TEST, convert, load, path, state
from selenitescore16 import read, stats


def loadpred(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[col], z[col])
        return f["pred"].astype(float), f["base"].astype(float)


def out(z, s, code, mode):
    c = convert(z, s, code, mode)
    te = z["test_" + s]
    return c[te][np.argsort(np.where(te)[1])]


def main():
    z = load()
    code = state(z)
    stat = stats(z)
    y = z["win"].astype(float)
    scopes = dict(exact=z["exact"], broad=~z["exact"])

    def score(p, card):
        grid = p.reshape(-1, 5, 3)
        return dict(win=(p * card).sum(1), reply=grid.sum(2), balance=grid.sum(1), trade=grid[:, 4].sum(1), joint=p)

    target = score(np.eye(15)[code], y[:, None])
    rows = []
    for s in SPLITS:
        p, card = loadpred(z, s, "link")
        orig = score(p, card)
        direct, b = read(z, s, "winner")
        joint, _ = read(z, s, "correct")
        grid = (orig["reply"][:, :, None] * orig["balance"][:, None, :]).reshape(-1, 15)
        prob = dict(
            link=orig,
            material=dict(win=b),
            direct=dict(win=direct["win"]),
            actor=dict(win=joint["win"], balance=joint["change"], trade=joint["trade"].sum(1)),
            independent=score(grid, card),
        )
        for mode in ("rise", "reply"):
            prob[mode] = dict(win=(out(z, s, code, mode) * p).sum(1))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            pred, c = loadpred(z, s, k)
            np.testing.assert_array_equal(c, card)
            prob[k] = score(pred, c)
        for k in ("link", "direct", "actor"):
            for ref, pred in prob.items():
                if ref == k or (k != "link" and ref != "material"):
                    continue
                for name, q in pred.items():
                    v = prob[k][name]
                    if ref == "independent" and name not in ("joint", "win"):
                        continue
                    a = (target[name] - q) ** 2
                    d = (target[name] - v) ** 2
                    if a.ndim == 2:
                        a, d = a.sum(1), d.sum(1)
                    for scope, m in scopes.items():
                        rows.append(
                            dict(
                                split=s,
                                scope=scope,
                                task=name,
                                model=k,
                                ref=ref,
                                n=m.sum(),
                                base=a[m].mean(),
                                score=d[m].mean(),
                                **stat[scope]((a - d)[m]),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seleniteconvert.csv", index=False, float_format="%.10f")
    print(df.query("task=='win' and ref=='material'").to_string(index=False))


if __name__ == "__main__":
    main()
