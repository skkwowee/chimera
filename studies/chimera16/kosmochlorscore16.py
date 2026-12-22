"""Kosmochlor. Does a threatened player have a teammate who can answer?

Score per living potential victim at the quarter-second pause.
An armed threat has an open unflashed probe within 45 degrees
and estimated readiness in eight ticks. A covered threat has
another teammate of the victim with such a line to that same
attacker. Pending adds lines projected for 125 or 375 ms. Mutual
requires the victim also has such a line. Alone and covered can
overlap if there are several threats. A reply by a named teammate
requires a strictly later gun kill. The broader reply also allows
other causes. Outcomes refer to the initial death plus 96 ticks
and a further 96 ticks from each subsequent kill for replies,
all truncated at round end. Development only.
"""

import numpy as np
import pandas as pd
from enstatitefan16 import reverse
from jadeitepress16 import sampled
from kosmochlorrelay16 import FILE, collect, labels
from omphacitemodel16 import FILE as FOCUS
from omphacitescore16 import (
    OUT,
    PRIOR,
    SAVE,
    assess_one,
    bank,
    conditions,
    development,
    injury,
    joint,
    label,
    loadkit,
    models,
    read,
    summary,
)

OPP = (np.arange(10)[:, None] < 5) * 5 + np.arange(5)
OTHER = np.arange(10)[:, None, None] % 5 != np.arange(5)


def support(z, m):
    banks = bank(z)
    risk = sampled(z, banks, loadkit(z))[m, ..., 0] > 0
    now = risk[..., 0]
    back = reverse(now)
    ready = now[:, OPP] & OTHER
    pending = risk[:, OPP, :, 1:].any(-1) & OTHER
    held = ready & risk[:, OPP, :, 1:].all(-1)
    return dict(threat=now, returning=back, ready=ready, pending=pending, held=held)


def subsets(z, m):
    a = conditions(z, m)
    s = support(z, m)
    threat = s["threat"]
    aid = s["ready"].any(3)
    later = s["pending"].any(3)
    extra = dict(
        covered=threat & aid,
        alone=threat & ~aid,
        mutual=threat & aid & s["returning"],
        pending=threat & ~aid & later,
        persist=threat & s["held"].any(3),
        unopposed=threat & ~aid & ~later,
        risk=threat,
        one_covered=threat & aid & (threat.sum(2, keepdims=True) == 1),
        one_alone=threat & ~aid & (threat.sum(2, keepdims=True) == 1),
    )
    a.update({k: v.any(2) for k, v in extra.items()})
    return a


def forecasts(z, m, s):
    raw = models(FILE, z, m, s)
    p = {k: v[:, :, :36] for k, v in raw.items()}
    p["focus"] = models(FOCUS, z, m, s)["focus"]
    p["augite"] = models(PRIOR, z, m, s)["split"]
    return p, {k: v[:, :, 36:].reshape(-1, 10, 5, 6) for k, v in raw.items()}


def expand(v):
    p = summary(v)
    p["early"] = (v[:, :, 11:20:2] - v[:, :, 31:]).sum(2)
    p["late"] = v[:, :, 31:].sum(2)
    p["safe"] = v[:, :, 10:20:2].sum(2)
    return p


def row_score(rows, z, m, fr, s, tag, h, task, y, p, key):
    i, j = np.where(h)
    assess_one(
        rows,
        dict(r=z["r"][m][i]),
        fr.iloc[i].reset_index(drop=True),
        s,
        np.ones(len(i), bool),
        tag,
        task,
        y[i, j],
        {k: v[i, j] for k, v in p.items()},
        key,
    )


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    masks = subsets(z, m)
    y, r, _, _ = labels(z)
    actual = expand(collect(y[m]))
    team = np.eye(36)[label(z, *injury(z)[:2])[0][m]]
    win = z["win"][m].astype(float)
    for tag, h in masks.items():
        print(tag, h.sum(), int(actual["death"][h].sum()), int(actual["reply"][h].sum()), flush=True)
    rows = []
    for s in ("strict", "teams", "maps"):
        raw, named = forecasts(z, m, s)
        pred = {k: expand(v) for k, v in raw.items()}
        with np.load(SAVE) as f:
            for k in ("r", "tick", "dt", "killer"):
                np.testing.assert_array_equal(f[k], z[k][m])
            rates = f[s + "_base_rates"]
        law = joint(z, m, s, raw)
        odds = {k: (v * rates).sum(1) for k, v in law.items()}
        for tag, h in masks.items():
            if tag in ("other", "backup", "gap", "miss", "hidden", "single", "wide"):
                continue
            if s != "strict" and tag not in ("live", "risk", "covered", "alone"):
                continue
            if h.sum() < 5:
                continue
            for task, a in actual.items():
                if tag not in ("live", "covered", "killer") and task not in ("death", "reply"):
                    continue
                row_score(rows, z, m, fr, s, tag, h, task, a, {k: v[task] for k, v in pred.items()}, "cover")
            if tag in ("live", "risk", "covered", "killer", "alone", "pending"):
                row_score(
                    rows,
                    z,
                    m,
                    fr,
                    s,
                    tag,
                    h,
                    "identity",
                    r[m, :, :, :5],
                    {k: v[:, :, :, :5] for k, v in named.items()},
                    "cover",
                )
                for task, y, p in (("win", win, odds), ("team", team, law)):
                    assess_one(rows, dict(r=z["r"][m]), fr, s, h.any(1), tag, task, y, p, "cover")
        print(s, {k: round(float(((v - win) ** 2).mean()), 8) for k, v in odds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "kosmochlorscore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
