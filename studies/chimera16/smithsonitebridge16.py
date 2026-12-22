"""Smithsonite. Evaluate reciprocal contact and transfer to territory.

Match the material, pressure and territory inputs in Wide. Refit the
11 outcome effects on training cases, then compare joint first-kill and
trade distributions at identical prices. Compare split odds of contact
then first damage against independent directional logits. Conditional
direction diagnostics divide by predicted unordered pair mass and
are scored only on unique first pairs, separately from forecasts.
Exploratory, development only.
"""

import numpy as np
import pandas as pd
from smithsonitecross16 import FILE as CROSS
from smithsonitescore16 import (
    FIRE,
    GPU,
    OUT,
    PRICE,
    REV,
    A,
    B,
    complete,
    development,
    gather,
    roles,
    sample,
    screen,
    subset,
)
from smithsonitevalue16 import (
    cues,
    economy,
    expit,
    force,
    geometry,
    groups,
    intervention,
    logistic,
    match,
    race,
    select,
    standard,
    territory,
)


def price(z, cv, data, effects, ev):
    v = np.zeros((len(ev), 101))
    row = np.arange(len(ev))
    for train, test in zip(*cv, strict=True):
        x = standard(data, train)
        x[:, 26:] *= 0.5
        beta = logistic(np.c_[x[train], effects[row[train], ev[train]]], z["win"][train], penalty=125)
        v[test] = expit((x[test] @ beta[:-11])[:, None] + effects[test] @ beta[-11:])
    return v


def main():
    d = development()[0]
    z = sample()
    frame = d.iloc[z["r"]]
    body, danger = force(z, cues(z), "full")
    effects = intervention(z, body, danger)
    ev = match(z)
    geo = geometry(z, frame)
    areas = select(z, body, danger, territory(z, frame, body, danger))
    x = np.c_[np.column_stack(economy(z, body, danger)), race(z, body, danger, geo, "contest"), areas["territory"]]
    h = screen(z)
    edge = z["edge"]
    actual = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    label = actual[:, :, None] & (z["trade"][:, None, None] == np.arange(2))
    valid = edge.max(1) == 1
    row = np.arange(len(h))
    pair = edge.argmax(1)
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(FIRE, z, s)
        q = gather(CROSS, z, s)
        old = gather(GPU, z, s)["direct_edges"]
        p = gather(PRICE, z, s)
        rates = price(z, cv, x, effects, ev)
        hit = {k: a[:, :, 0] for k, a in q.items()}
        hit.update(path=f["path"][:, :, 0], full=f["full"][:, :, 0])
        death = {k: a[:, :, 1:3] for k, a in q.items() if a.shape[2] > 1}
        death.update(
            previous=old,
            full=f["full"][:, :, 1:3],
            path=f["path"][:, :, 1:3],
            raw=f["raw"][:, :, 1:3],
            stage=f["path"][:, :, 3:5],
        )
        death["average"] = (death["linked"] + death["path"]) / 2
        wins = {k: (rates * complete(a)).sum(1) for k, a in death.items()}
        wins["named"] = p["previous"]
        for tag, mask in [("hidden", h), ("all", h | ~h)]:

            def score(task, y, v, main, mask=mask, tag=tag, s=s):
                subset(rows, z, frame, s, mask, tag, task, y, v, main)

            score("pair", complete(edge), {k: complete(a) for k, a in hit.items()}, ["linked"])
            score(
                "contact",
                complete(edge[:, :25] + edge[:, REV[:25]]),
                {k: complete(a[:, :25] + a[:, REV[:25]]) for k, a in hit.items()},
                ["linked"],
            )
            score("kill", complete(label), {k: complete(a) for k, a in death.items()}, ["linked", "path"])
            score(
                "victim",
                complete(z["death"]),
                {k: complete(roles(a.sum(2))) for k, a in death.items()},
                ["linked", "path"],
            )
            score("win", z["win"], wins, ["linked", "path", "average"])
            side = pair < 25
            first = np.where(side, pair, REV[pair])
            direction = {k: a[row, first] / (a[row, first] + a[row, REV[first]]).clip(1.0e-15) for k, a in hit.items()}
            subset(rows, z, frame, s, mask & valid, tag, "given_contact", side, direction, ["linked"])
        print(s, {k: round(((v - z["win"]) ** 2).mean(), 7) for k, v in wins.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "smithsonitebridge.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
