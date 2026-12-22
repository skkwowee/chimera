"""Crocidolite. Does the single-death correction help round forecasts?

Carry the Lepidocrocite identity adjustment through the complete
injury table. Take the maximum possible move from both gun deaths
and neither to each single death, weighted by how likely each
player is to be the other's first source given a gun death. Take
the removed mass proportionally from all nine surviving injury
combinations. This preserves every player's injury probabilities
and each team's total injury distribution. None restricts the
move to cases where neither took damage. Compare the same change
using actual finisher predictions, and changing individual risks
as well. Keep the estimated cross terms and branch prices fixed.
Use all opposing pairs in the greedy matching. Development only.
"""

import numpy as np
import pandas as pd
from crocidolitescore16 import FILE as FINISH
from crocidolitescore16 import MAIN, reduce
from lepidocrocitescore16 import (
    FILE,
    OUT,
    PRICE,
    TEMPO,
    adjustments,
    assess_one,
    combine,
    development,
    injury,
    label,
    match,
    order,
    projected,
    read,
    selected,
    team,
)


def fraction(q, seq):
    a, both, naive, _ = projected(q)
    r = both / naive.clip(1e-16)
    assert r.max() <= 1.000001
    return r[np.arange(len(a))[:, None], seq]


def transfer(table, weight, none=False):
    v = table.copy()
    alive = v[:, :, :3, :3].copy()
    if none:
        alive[:, :, 1:] = 0
        alive[:, :, :, 1:] = 0
    amount = alive.sum((2, 3))
    limit = np.minimum(amount, table[:, :, 3, 3])
    shift = alive * ((weight * limit) / amount.clip(1e-30))[:, :, None, None]
    v[:, :, :3, :3] -= shift
    v[:, :, :3, 3] += shift.sum(3)
    v[:, :, 3, :3] += shift.sum(2)
    v[:, :, 3, 3] -= shift.sum((2, 3))
    assert v.min() > -1e-12
    for axis in (2, 3):
        np.testing.assert_allclose(v.sum(axis), table.sum(axis), atol=1e-8)
    return v.clip(0, 1)


def table_for(q, cross):
    a, mutual, _, _ = projected(q)
    seq = order(mutual)
    table, _ = match(a, seq, cross)
    return table, seq, fraction(q, seq)


def models(tempo, raw, cross):
    table, seq, f = table_for(tempo, cross)
    old, strength = adjustments(tempo)
    p = {k: old[k] for k in ("corrected", "product")}
    p.update(
        context=combine(table),
        identity=combine(transfer(table, f)),
        none=combine(transfer(table, f, True)),
        half=combine(transfer(table, f * 0.5)),
        shifted=combine(transfer(table, fraction(tempo, (seq // 5) * 5 + (seq + 1) % 5))),
        maximum=combine(transfer(table, np.ones_like(f))),
    )
    g = f.copy()
    g[:, 1:] = 0
    p["first_only"] = combine(transfer(table, g))
    for key, v in raw.items():
        q = reduce(v)
        p[key + "_weights"] = combine(transfer(table, fraction(q, seq)))
    for v in p.values():
        for axis in (1, 2):
            np.testing.assert_allclose(
                v.reshape(-1, 6, 6).sum(axis), p["product"].reshape(-1, 6, 6).sum(axis), atol=3e-6
            )
    for key, v in raw.items():
        a, _, g = table_for(reduce(v), cross)
        p[key + "_full"] = combine(transfer(a, g))
    return p, strength


def main():
    z = read()
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    allrows = np.ones(m.sum(), bool)
    truth = team(np.eye(36)[idx[m]])
    rows = []
    for s in ("strict", "teams", "maps"):
        tempo = selected(TEMPO, z, s, m, ["tempo"])["tempo"]
        raw = selected(FINISH, z, s, m, MAIN)
        cross = selected(FILE, z, s, m, ["context"])["context"][:, 160:].reshape(-1, 25, 3, 3)
        old = selected(PRICE, z, s, m, ("rates", "ferberite", "state"))
        prob, strength = models(tempo, raw, cross)
        pred = {k: team(v) for k, v in prob.items()}
        win = {k: (v * old["rates"]).sum(1) for k, v in prob.items()}
        win.update(state=old["state"], ferberite=old["ferberite"])
        for tag, ok in (("all", allrows), ("high", strength >= 0.02)):
            for task in ("joint", "balance", "deaths", "death", "both", "wounds"):
                assess_one(
                    rows, here, fr, s, ok, tag, task, truth[task], {k: p[task] for k, p in pred.items()}, "identity"
                )
            assess_one(rows, here, fr, s, ok, tag, "win", z["win"][m], win, "identity")
        print(s, {k: round(float(((v - truth["joint"]) ** 2).sum(1).mean()), 7) for k, v in prob.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocidolitefold.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
