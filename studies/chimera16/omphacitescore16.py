"""Omphacite. Score live players under current aim and return aim.

Focus adds range-weighted proximity to a clear probe. Compare with
Angle's fixed cones, Response's additional movement and contextual
terms and Augite's original fit. Tight requires a clear probe, an
estimated transverse miss within 14 units and a gun estimated ready
within four ticks. Return requires the same from the opponent.
Separate estimated contact from any recent shot, step or flash.
Use unchanged opponent associations and branch prices for round
forecasts. Per-living-player and per-reading development results.
"""

import numpy as np
import pandas as pd
from jadeitescore16 import (
    OLD,
    OUT,
    PRIOR,
    SAVE,
    assess_one,
    bank,
    collect,
    conditions,
    context,
    development,
    injury,
    label,
    loadkit,
    models,
    read,
    selected,
    summary,
    truth,
)
from omphacitemodel16 import FILE, reverse, signals


def subsets(z, m):
    masks = conditions(z, m)
    s = signals(z, bank(z), loadkit(z), "focus")
    own = s["screen"] & (s["miss"] <= 14) & s["ready"]
    threat = reverse(own)
    center = reverse(s["near"] & s["ready"])
    old = reverse(s["old"])
    masks.update(
        {
            k: v[m]
            for k, v in dict(
                center=center.any(2),
                tight=threat.any(2),
                unanswered=(threat & ~own).any(2),
                returnable=(threat & own).any(2),
                fresh=(threat & ~old).any(2),
                held=(threat & old).any(2),
                settled=(threat & reverse(s["slow"])).any(2),
                moving=(threat & ~reverse(s["slow"])).any(2),
                away=(center & ~threat).any(2),
                cue=(threat & (s["foot"] | s["gun"])).any(2),
                firing=(threat & reverse(s["shot"])).any(2),
            ).items()
        }
    )
    return masks


def forecasts(z, m, s):
    q = models(FILE, z, m, s)
    q["augite"] = models(PRIOR, z, m, s)["split"]
    return q


def joint(z, m, s, raw):
    cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    return {k: context(v.astype(float), cross)[2] for k, v in raw.items()}


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    masks = subsets(z, m)
    actual = summary(collect(truth(z))[m])
    team = np.eye(36)[label(z, *injury(z)[:2])[0][m]]
    win = z["win"][m].astype(float)
    for tag, h in masks.items():
        print(tag, h.sum(), int(actual["death"][h].sum()), int(actual["reply"][h].sum()), flush=True)
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = forecasts(z, m, s)
        pred = {k: summary(v) for k, v in raw.items()}
        with np.load(SAVE) as f:
            for k in ("r", "tick", "dt", "killer"):
                np.testing.assert_array_equal(f[k], z[k][m])
            rates = f[s + "_base_rates"]
        law = joint(z, m, s, raw)
        odds = {k: (v * rates).sum(1) for k, v in law.items()}
        for tag, h in masks.items():
            if tag in ("other", "backup", "gap", "miss", "hidden"):
                continue
            if s != "strict" and tag not in ("live", "tight", "center", "unanswered", "returnable"):
                continue
            if h.sum() < 5:
                continue
            i, j = np.where(h)
            for task, y in actual.items():
                if tag not in ("live", "tight", "killer") and task != "death":
                    continue
                q = {k: v[task][i, j] for k, v in pred.items()}
                assess_one(
                    rows,
                    dict(r=z["r"][m][i]),
                    fr.iloc[i].reset_index(drop=True),
                    s,
                    np.ones(len(i), bool),
                    tag,
                    task,
                    y[i, j],
                    q,
                    "focus",
                )
            if tag in ("live", "tight", "unanswered", "returnable"):
                for task, y, p in (("win", win, odds), ("team", team, law)):
                    assess_one(rows, dict(r=z["r"][m]), fr, s, h.any(1), tag, task, y, p, "focus")
        print(s, {k: round(float(((v - win) ** 2).mean()), 8) for k, v in odds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "omphacitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
