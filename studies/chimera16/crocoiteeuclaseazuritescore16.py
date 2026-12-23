"""Conditional sight diagnostics and prospective reply forecasts.
The first link used for prospective scores is always marginalized."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuritenet16 import DATA, FILE, MODES, OUT, SPLITS
from crocoiteeuclasesphenescore16 import COVER, GRID, counts, graph, labels, law, load, price, score, units


def trade(p):
    return p / p.sum(1, keepdims=True).clip(1)


def components(b, d, c, split):
    a, l = d["a"], d["l"]
    z = c[split + "_cover_seq"].astype(float)
    seq = law(b, z)
    normal, reply, again = graph(b)[-3:]
    raw = z[a].reshape(-1, 10, 5)[np.arange(len(a)), 5 * (1 - l // 25) + l % 5]
    who = raw * (d["mask"])
    den = (1 + z @ (normal | reply | again).T)[a, l]
    base = who / den[:, None]
    mass = seq[a, l, 0]
    np.testing.assert_allclose(base.sum(1) * mass, seq[a, l, 1], atol=1e-7)
    return seq, mass, base


def update(seq, d, p):
    # Preserve the relative probability of all nontrade outcomes.
    a, l = d["a"], d["l"]
    base = seq[a, l]
    target = base[:, 0] * p.sum(1)
    ratio = (base[:, 0] - target) / (base[:, 0] - base[:, 1]).clip(1e-80)
    v = base * ratio[:, None]
    v[:, 0] = base[:, 0]
    v[:, 1] = target
    v[np.arange(len(l)), 4 - l // 25] += target - base[:, 1] * ratio
    out = np.zeros_like(seq)
    out[a, l] = v
    return out


def evaluate(file, modes, suffix):
    b, z, d0, _ = load()
    y, v, t, _, tie = labels(b, z)
    f, g, *_ = graph(b)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(DATA) as obj:
        d = dict(obj)
    obs = d["obs"]
    ok = d["ok"]
    valid = d["valid"]
    now = d["before"][obs]
    new = d["future"] & ~now
    possible = d["mask"][obs] & ~now
    cuts = units(
        dict(r=ids),
        r,
        dict(all=~tie, first=valid, matched=ok, hidden=ok & ~now.any(1), choices=ok & (d["mask"][obs].sum(1) > 1)),
    )
    rows = []
    lost = (f.astype(int) + g).reshape(-1, 2, 25).sum(2)
    margin = lost[:, 1] - lost[:, 0]
    with np.load(file) as obj, np.load(COVER) as c:
        for split in SPLITS:
            seq, mass, base = components(b, d, c, split)
            table, state = price(b, lost, tie, split)
            val = {}
            cond = {}
            sight = {}
            models = {"sequence": base}
            for mode in modes:
                a = obj[split + "_" + mode].astype(float)
                if mode == "direct":
                    models[mode] = trade(a[:, :, 0])
                    continue
                p = a[obs, :, 0]
                opened = p * possible
                chance = 1 - (1 - opened).prod(1)
                sight[mode] = np.c_[
                    ((p - d["future"]) ** 2).sum(1),
                    ((opened - new) ** 2).sum(1),
                    (chance - new.any(1)) ** 2,
                    ((p - d["earlier"]) ** 2).sum(1),
                ]
                models[mode + "raw"] = trade(a[:, :, 1])
                models[mode + "via"] = trade(a[:, :, 2])
            if "reactvia" in models:
                models["blend"] = (models["reactvia"] + base) * 0.5
            for name, p in models.items():
                xp = update(seq, d, p)
                if name == "sequence":
                    np.testing.assert_allclose(xp, seq, atol=1e-8)
                outcome = counts(xp)
                pt = xp[:, :, 1].sum(1)
                q = p[obs]
                cond[name] = np.c_[(q.sum(1) - y) ** 2, ((q - d["answer"]) ** 2).sum(1)]
                val[name] = np.c_[
                    (pt - y) ** 2,
                    ((outcome * table).sum(1) - b["win"]) ** 2,
                    (outcome @ (GRID[:, 1] - GRID[:, 0]) - margin) ** 2,
                ]
            for ref in ("sequence", "direct", "reactraw"):
                if ref not in models:
                    continue
                score(rows, d0, {"all": cuts["all"]}, split, "prospective", val, ["trade", "win", "margin"], ref)
                score(
                    rows,
                    d0,
                    {k: cuts[k] for k in ["first", "matched", "hidden"]},
                    split,
                    "given",
                    cond,
                    ["given_trade", "given_link"],
                    ref,
                )
            for ref in ("static", "motion", "react"):
                if ref in sight:
                    score(
                        rows,
                        d0,
                        {"matched": cuts["matched"]},
                        split,
                        "sight",
                        sight,
                        ["sight", "open", "any_open", "previous"],
                        ref,
                    )
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseazurite" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, MODES, "score")
