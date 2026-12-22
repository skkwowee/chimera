"""Omphacite. Estimate later damage conversion given slow open aim.

For initially open lines, estimate the later damage frequency among
slow open outcomes on training games only. Split by prior speed and
whether the shooter fires through the sample. Use predicted mass for
both firing branches at test, adding no held labels. Compare to the
neural conditional forecast and an equal blend. Include all eligible
training clocks. Binary Brier and first-per-round alarms, development
follow-up after inspecting underprediction.
"""

import numpy as np
import pandas as pd
from omphacitepath16 import FILE, OUT, assess_one, bank, development, labels, models, read, reverse, side, terms
from omphaciteprice16 import groups


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    use, sight, c, v, t, _ = labels(z)
    m = (z["dt"] == 16) & use
    line = sight[..., 0] & use[:, None, None]
    fast = reverse(side(bank(z)["base"], 13, 39)) > 0.24
    i, j, k = np.where(line[m])
    here = dict(r=z["r"][m][i])
    fr = frame.iloc[m].iloc[i].reset_index(drop=True)
    rows = []
    for s, (tr, te) in groups(d, dict(r=z["r"], frame=frame)):
        raw = models(FILE, z, z["dt"] == 16, s)["sequence"][i, j, k]
        q = terms(raw)
        a = q["phase"]
        truth = ((c % 4 == 2) & (v > 0))[m][i, j, k]
        speed = fast[m][i, j, k]
        fit = np.zeros(len(i))
        for before in (False, True):
            for code in (2, 6):
                ok = line & (fast == before) & (c == code)
                n = ok.sum((1, 2))
                hits = (ok & (v > 0)).sum((1, 2))
                rate = (tr @ hits + 1) / (tr @ n + 2)
                fit += (speed == before) * a[:, code] * (te[:, m].T @ rate)[i]
        p = dict(sequence=q["setup"], rate=fit, blend=0.5 * (fit + q["setup"]))
        for name, h in (("open", np.ones(len(i), bool)), ("fast", speed), ("slow", ~speed)):
            assess_one(rows, here, fr, s, h, name, "setup", truth.astype(float), p, "rate")
        delay = t[m][i, j, k]
        for key, score in p.items():
            same = np.where(speed, score, 0)
            top = np.zeros(m.sum())
            np.maximum.at(top, i, same)
            sel = np.flatnonzero((same == top[i]) & (same >= 0.2))
            calls = sel[np.unique(here["r"][sel], return_index=True)[1]]
            hit = truth[calls]
            rows.append(
                dict(
                    split=s,
                    scope="call",
                    task="fast",
                    model=key,
                    n=len(calls),
                    hits=hit.sum(),
                    observed=hit.mean(),
                    forecast=score[calls].mean(),
                    lead=np.median(delay[calls[hit]]) / 64,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "omphacitecal.csv", index=False, float_format="%.9f")
    print(df[(df.split == "strict") & (df.scope == "call")].to_string(index=False))


if __name__ == "__main__":
    main()
