"""Johannsenite. Compare identical rival networks with and without
identity supervision. Brier sums class errors for named outcomes.
Prices fit round win given resources and eventual kill and death,
then average over the product of forecast marginals. This independence
approximation can overstate mutual kills. Direct uses the win head only.
One reading per round for First, first miss per recent kill for After.
Series intervals condition on forecasts. Development only.
"""

import numpy as np
import pandas as pd
from johannsenitenet16 import FILE, development, e, g, m


def price(z, cv):
    win = z["win"].astype(float)
    core = z["core"]
    flags = (z["y"][:, 2:] > 0) * 4.0
    law = np.empty((len(win), 4))
    direct = np.empty(len(win))
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        a = m.logistic(x, win[tr], penalty=120)
        b = m.logistic(np.c_[x, flags[tr]], win[tr], penalty=120)
        query = st(core[te])
        direct[te] = m.expit(query @ a)
        law[te] = m.expit((query @ b[:-2])[:, None] + 4 * np.array([0, b[-2], b[-1], b[-2:].sum()]))
    return direct, law


def losses(z, p, prices):
    body = p[:, :28].reshape(-1, 4, 7).astype(float)
    y = z["y"]
    event = 1 - body[:, :, 0]
    k, d = event[:, 2], event[:, 3]
    linked = (prices * np.c_[(1 - k) * (1 - d), k * (1 - d), (1 - k) * d, k * d]).sum(1)
    return np.c_[
        (event - (y > 0).astype(float)) ** 2,
        ((body - np.eye(7)[y]) ** 2).sum(2),
        (p[:, -1] - z["win"]) ** 2,
        (linked - z["win"]) ** 2,
    ]


def main():
    with np.load(FILE) as f:
        z = dict(f)
    d = development()[0]
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    first = e.first_crossing(z, np.ones(len(r)), 0)
    scopes = dict(all=np.arange(len(r)), first=first, after=np.flatnonzero(z["first"]))
    print({k: len(v) for k, v in scopes.items()})
    rows = []
    names = ["give", "take", "kill", "death", "target", "source", "victim", "killer", "win", "linked"]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        base, law = price(z, cv)
        scores = {key.split("_")[1]: losses(z, p, law) for key, p in z.items() if key.startswith(split + "_")}
        for scope, i in scopes.items():

            def compare(a, b, labels, left, right, i=i, split=split, scope=scope):
                g.summarize(rows, frame.iloc[i], "brier", split, scope, a + "_vs_" + b, labels, left[i], right[i])

            for a, b in (
                ("blind", "named"),
                ("named", "support"),
                ("named", "move"),
                ("reverse", "move"),
                ("wrong", "named"),
                ("old", "named"),
                ("mirror", "named"),
            ):
                if a not in scores or (scope != "all" and a in ("wrong", "old", "mirror", "reverse")):
                    continue
                compare(a, b, names, scores[a], scores[b])
            for arm in ("direct", "named", "support", "move", "blind"):
                direct = scores[arm][:, 8:9]
                compare("resources", arm, ["win"], ((base - z["win"]) ** 2)[:, None], direct)
                if arm != "direct":
                    compare(
                        "direct", arm, ["win", "linked"], np.repeat(scores["direct"][:, 8:9], 2, 1), scores[arm][:, 8:]
                    )
                    compare("resources", arm, ["linked"], ((base - z["win"]) ** 2)[:, None], scores[arm][:, 9:])
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "johannsenitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
