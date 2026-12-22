"""Jadeite. Does projected overlap identify multi-angle gun risk?

All cohorts use current and earlier readings only. Threats use
Enstatite's facing, flash and gun readiness cutoffs and 30-degree
wide definition. Persist requires the same two distinct opponents
at 0, +8, +24 in the frozen-motion projection. Forming requires
fewer than two now and two at a later projected sample. Keep
separate counts for exactly two and more. Per living player and
per reading scores. Held development forecasts, series intervals.
"""

import numpy as np
import pandas as pd
from akaganeitescore16 import injury, label
from augitelink16 import OLD, context, selected, terms
from enstatiteangles16 import gap
from enstatitescore16 import OUT, PRIOR, assess_one, bank, conditions, development, loadkit, models, read
from jadeitepress16 import FILE, collect, sampled, truth
from riebeckiteprice16 import SAVE


def subsets(z, m):
    masks = conditions(z, m)
    v = sampled(z, bank(z), loadkit(z))[m, ..., 0] > 0
    count = v.sum(2)
    cross = masks["cross"]
    wide = masks["wide"]
    np.testing.assert_array_equal(cross, count[:, :, 0] >= 2)
    two = count[:, :, 0] == 2
    persist = v.all(3).sum(2) >= 2
    masks.update(
        tight=cross & ~wide,
        two=two,
        three=count[:, :, 0] > 2,
        wide_two=two & wide,
        tight_two=two & ~wide,
        persist=persist,
        broken=cross & ~persist,
        forming=~cross & (count[:, :, 1:].max(2) >= 2),
        new=(count[:, :, 0] == 0) & (count[:, :, 1:].max(2) > 0),
    )
    return masks


def forecasts(z, m, s):
    raw = models(FILE, z, m, s)
    raw["augite"] = models(PRIOR, z, m, s)["split"]
    return raw


def summary(v):
    p = terms(v[:, :, :31])
    return dict(
        full=p["full"], death=p["death"], kill=p["safe_pair"] + p["fall_pair"], reply=p["fallen"], hit=1 - v[:, :, 20]
    )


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
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        joint = {k: context(v.astype(float), cross)[2] for k, v in raw.items()}
        odds = {k: (v * rates).sum(1) for k, v in joint.items()}
        for tag, h in masks.items():
            if tag in ("other", "backup", "gap", "miss", "hidden", "flash"):
                continue
            if s != "strict" and tag not in ("live", "cross", "two", "persist", "forming", "new", "wide"):
                continue
            if h.sum() < 5:
                continue
            i, j = np.where(h)
            for task, y in actual.items():
                if tag not in ("live", "cross", "forming") and task not in ("death", "full"):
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
                    "angle",
                )
            if tag in ("live", "cross", "wide", "persist", "forming", "new"):
                for task, y, p in (("win", win, odds), ("team", team, joint)):
                    assess_one(rows, dict(r=z["r"][m]), fr, s, h.any(1), tag, task, y, p, "angle")
        if s == "strict":

            def perspective(w):
                return np.where(np.arange(10) < 5, 1 - w[:, None], w[:, None])

            for key in ("angle", "augite"):
                for cut in ("all", "two"):
                    mask = dict(masks)
                    if cut == "two":
                        for k in ("wide", "tight", "cross"):
                            mask[k] = mask[k] & mask["two"]
                    r = []
                    gap(
                        r,
                        z,
                        m,
                        fr,
                        mask,
                        dict(death=actual["death"], win=perspective(win)),
                        dict(death=pred[key]["death"], win=perspective(odds[key])),
                    )
                    for v in r:
                        v.update(estimate=key, threats=cut)
                    rows += r
        print(s, {k: round(float(((v - win) ** 2).mean()), 8) for k, v in odds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "jadeitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
