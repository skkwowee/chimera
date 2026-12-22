"""Omphacite. Estimate round value from one named duel.

Pick the closest alignment among current and projected clear
probes. Favor earlier samples and ready shooters. Break ties
by proximity. No future inputs. On one sampled reading per kill
with scheduled coverage, fit logistic prices for later outcomes
alone, also with early action, and state alone. Integrate over
held forecasts. Compare to Focus predicting earlier injuries too.
Development only.
"""

import numpy as np
import pandas as pd
from enstatitefan16 import side
from omphacitepath16 import (
    FILE,
    OUT,
    apart,
    assess_one,
    bank,
    development,
    labels,
    loadkit,
    models,
    read,
    reverse,
    sampled,
)
from omphaciteprice16 import choose_rows, design, fields, groups, price
from omphacitescore16 import SAVE, forecasts, joint


def choose(z, b, kit):
    v = sampled(z, b, kit)
    line = v[..., 3] * reverse(side(b["base"], 11, 37) == 0)[..., None]
    power = ((line + v[..., 1]) * np.array([1, 0.75, 0.55])).max(3)
    d = b["base"][..., 1]
    proximity = np.concatenate([d, d.transpose(0, 2, 1)], 1)
    valid = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    rank = np.where(valid, power + 0.00001 * proximity, -1)
    i, j = np.unravel_index(rank.reshape(len(rank), 50).argmax(1), (10, 5))
    row = np.arange(len(i))
    assert valid[row, i, j].all()
    now = line[row, i, j, 0] >= np.exp(-45 / 12)
    soon = line[row, i, j, 1:].max(1) >= np.exp(-45 / 12)
    return i, j, now, soon, np.where(i < 5, 1.0, -1.0)


def basis(sign, full):
    phase, level = np.divmod(np.arange(32), 4)
    shot = phase >= 4
    slow = phase % 4 == 2
    contact = (phase % 4 == 1) | slow
    hit = level > 0
    kill = level >= 2
    raw = np.c_[hit, kill, level == 3]
    if full:
        raw = np.c_[raw, shot, slow, contact, phase % 4 == 3, shot & hit, slow & hit, slow & kill]
    return 3.5 * raw[None] * sign[:, None, None]


def main():
    z = read()
    d = development()[0]
    b = bank(z)
    kit = loadkit(z)
    i, j, now, soon, sign = choose(z, b, kit)
    use, _, code, level, _, _ = labels(z)
    row = np.arange(len(i))
    y = code[row, i, j] * 4 + level[row, i, j]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    keep = z["dt"] == 16
    m = keep & use
    sel = choose_rows(z) & use
    x = np.c_[design(z, d)[0], fields(z, b, kit, "center"), sign * now, sign * soon, sign]
    null = np.zeros((len(i), 1, 0))
    truth = np.eye(32)[y]
    win = z["win"][m]
    here = dict(r=z["r"][m])
    fr = frame.iloc[m].reset_index(drop=True)
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        raw = models(FILE, z, keep, s)
        p = {k: v[np.arange(m.sum()), i[m], j[m]] for k, v in raw.items()}
        p["product"] = apart(p["sequence"])
        q = {"state": price(z, x, null, np.ones((len(i), 1)), sel, cv)[m, 0]}
        for full in (False, True):
            rates = price(z, x, basis(sign, full), truth, sel, cv)[m]
            for k, v in p.items():
                if full or k in ("sequence", "direct"):
                    q[k if full else "late_" + k] = (v * rates).sum(1)
        with np.load(SAVE) as f:
            rates = f[s + "_base_rates"]
        v = joint(z, keep, s, {"focus": forecasts(z, keep, s)["focus"]})
        q["all_players"] = (v["focus"] * rates).sum(1)[m[keep]]
        for k, h in (
            ("all", np.ones(m.sum(), bool)),
            ("now", now[m]),
            ("soon", ~now[m] & soon[m]),
            ("closed", ~now[m] & ~soon[m]),
        ):
            assess_one(rows, here, fr, s, h, k, "win", win, q, "sequence")
        print(s, {k: round(((u - win) ** 2).mean().item(), 8) for k, u in q.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "omphacitecost.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
