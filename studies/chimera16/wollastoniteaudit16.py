"""Wollastonite. Alert before a future firearm kill and its trade.

Take the highest forecast helper at the first qualifying tick of
each development round. Require that player to be the next killer's
actual trader. Also score a weaker claim that any trade will occur.
Report median lead both to initial kill and to reply. Cycle scores
among living teammates as a fixed wrong-person control. Brier intervals
resample series with predictions fixed. No player guidance.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from wollastoniteanswer16 import decode, development, e, g, goals, m, read


def rotate(p, live):
    v = p.reshape(-1, 2, 5)
    mask = live.reshape(-1, 2, 5)
    assert v[~mask].max() < 1e-6
    rank = mask.cumsum(2) - 1
    source = np.take_along_axis(
        np.argsort(~mask, axis=2, kind="stable"), (rank - 1) % mask.sum(2, keepdims=True), axis=2
    )
    out = np.take_along_axis(v, source, axis=2) * mask
    np.testing.assert_allclose(out.sum(2), v.sum(2), atol=1e-6)
    return out.reshape(-1, 10)


def main():
    z, q = read()
    r = z["r"]
    meta = development()[0].iloc[r].reset_index(drop=True)
    _, named = goals(q)
    occurred = named > 0
    rows = []
    for split in ("strict", "teams", "maps"):
        prob = decode(q[split + "_paired"], z)["name"][:, 1:]
        wrong = rotate(prob, z["live"])
        goal = np.eye(11)[named][:, 1:]
        losses = [((v - goal) ** 2).sum(1, keepdims=True) for v in (wrong, prob)]
        g.summarize(rows, meta, "brier", split, "all", "wrong_vs_real", ["name"], *losses)
        if split != "strict":
            continue
        for role in ("any", "actor", "mate", "enemy", "top"):
            ally = np.arange(10) // 5 == z["u"][:, None] // 5
            actor = np.arange(10) == z["u"][:, None]
            mask = dict(actor=actor, mate=ally & ~actor, enemy=~ally).get(role, z["live"])
            v = prob * mask
            who = v.argmax(1)
            score = v.sum(1) if role == "any" else v.max(1)
            success = occurred if role == "any" else named == who + 1
            for cut in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                i = e.first_crossing(z, score, cut)
                if not len(i):
                    continue
                h = i[success[i]]
                lag = q["lag"][h]
                delay = q["delay"][h]
                rows.append(
                    dict(
                        panel="call",
                        split=split,
                        scope=role,
                        design="paired",
                        cut=cut,
                        rounds=len(np.unique(r)),
                        calls=len(i),
                        hits=len(h),
                        false=len(i) - len(h),
                        other=occurred[i].sum() - len(h),
                        no_kill=(q["first"][i] == 0).sum(),
                        forecast=score[i].mean(),
                        observed=success[i].mean(),
                        first_s=np.median(lag) / 64 if len(h) else np.nan,
                        reply_s=np.median(lag + delay) / 64 if len(h) else np.nan,
                        usable=(lag >= 16).sum(),
                    )
                )
                if role == "top" and cut == 0.2:
                    for flag in (True, False):
                        subset = i[(success[i] == flag) & (q["lag"][i] >= 16) & (q["lag"][i] <= 64)]
                        if not len(subset):
                            continue
                        j = subset[score[subset].argmax()]
                        rec = meta.iloc[j]
                        v0 = (q["first"][j] - 1) // 5
                        k0 = (q["first"][j] - 1) % 5 + 5 * (v0 < 5)
                        print(
                            rec.pair,
                            rec["map"],
                            rec["round"],
                            z["t"][j],
                            slot(z["u"][j]),
                            slot(v0),
                            slot(k0),
                            slot(who[j]),
                            score[j],
                            q["lag"][j],
                            q["delay"][j],
                            named[j],
                            flag,
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "wollastoniteaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
