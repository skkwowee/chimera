"""Spodumene. Price intervention before harm separately from trades.

Fit a ridge linear probability correction around the training fold's
resource anchor, scaled by its local slope. Train with observed counts,
pair death state and role outcomes. Integrate using their expectations.
Additivity before clipping needs no assumption of independence. Observed
rows are retrospective diagnostics only. Development only.
"""

import numpy as np
import pandas as pd
from monaziteear16 import START, splits
from prehnitescore16 import price
from scipy.special import expit
from spodumenerole16 import OUT, SPLIT, boot, data, design, intercept, observed, pair, path, prepare, read, refit
from viburnumvalue16 import count_grid, counts


def forecasts(z, d, s, stuff):
    p = read(z, s, "chain", path)
    gp = refit(z, d, stuff, s, p)
    law, truth, y = pair(z, d, p)
    mask = np.zeros(len(law), bool)
    mask[d["masks"]["wounded"]] = True
    loss = z["loss"]
    given = counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    expected = np.einsum("ns,nsd->nd", p["count"], count_grid(z["count"]))
    pred = dict(bay=(price(z, s)[0] * p["count"]).sum(1))
    blocks = [(given, expected), (truth * 3, law * 3), (y * 4, gp["local"] * 4)]
    with np.load(START) as f:
        offset = expit(f[s][..., 0].astype(float))
    for h, (u, b) in enumerate(zip(*splits(z["d"], z["t"], s), strict=True)):
        a = u & mask
        use = b & mask
        anchor = offset[h]
        slope = 4 * anchor * (1 - anchor)
        x = intercept(np.c_[design(z["source"]["objective"], a), 0.3 * design(stuff["local"], a)])
        delta = z["y"] - anchor
        for size, key in enumerate(("direct", "counts", "players", "order")):
            target = np.column_stack([x, *[o for o, _ in blocks[:size]]])
            train = target[a] * slope[a, None]
            coef = np.linalg.solve(train.T @ train + 80 * np.eye(train.shape[1]), train.T @ delta[a])
            cases = {key: [f for _, f in blocks[:size]]}
            if size == 3:
                cases.update(general=[expected, law, gp["general"] * 4], observed=[given, truth * 3, y * 4])
            if size == 2:
                cases.update(observed_pair=[given, truth * 3])
            for name, c in cases.items():
                inputs = np.column_stack([x[use], *[w[use] for w in c]])
                pred.setdefault(name, np.zeros(len(law)))[use] = (anchor[use] + slope[use] * (inputs @ coef)).clip(0, 1)
    return pred


def main():
    z = data()
    d = observed(z)
    stuff = prepare(z, d, ("local",))
    masks = {k: i for k, i in d["masks"].items() if k != "all"}
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        book = forecasts(z, d, s, stuff)
        pairs = [("order", k) for k in ("counts", "direct", "players", "general", "bay")]
        pairs += [("players", "counts"), ("counts", "direct"), ("observed", "observed_pair")]
        for scope, i in masks.items():
            for model, ref in pairs:
                u, w = [(book[name][i] - z["y"][i]) ** 2 for name in (model, ref)]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=len(i),
                        score=u.mean(),
                        base=w.mean(),
                        **stats[scope](w - u),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "spodumenewin.csv", index=False, float_format="%.10f")
    print(df.query("scope=='wounded' and model=='order' and ref=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
