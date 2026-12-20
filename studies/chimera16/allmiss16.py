"""Development-only failure audit for spaced allspace sequence calls.

History is opposing untied firearm injuries in -32..-1 ticks across the
entire round, including ineligible impacts. Exchange is only helper versus
the original shooter in 1..32 ticks. No exchange does not imply silence.
Early round end and subsequent unrelated hits are descriptive labels only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    z = dict(np.load(OUT / "allhit-local.npz"))
    d = load_forecasts()[0]
    r, t, i, j = [z[key].astype(int) for key in ("r", "tick", "i", "j")]
    assert ((r >= 0) & (r < len(d))).all()
    flags = np.zeros((len(t), 6), bool)
    for idx in pd.Series(r).groupby(r).indices.values():
        gap = t[idx, None] - t[idx]
        past = (gap >= 1) & (gap <= 32)
        future = (gap >= -32) & (gap < 0)
        victim = j[idx, None] == j[idx]
        shooter = i[idx, None] == i[idx]
        flags[idx] = np.column_stack(
            [
                past.any(1),
                (past & victim).any(1),
                (past & shooter).any(1),
                (past & victim & shooter).any(1),
                (future & victim & shooter).any(1),
                (future & (j[idx, None] == i[idx]) & (i[idx, None] == j[idx])).any(1),
            ]
        )
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"allspace-{split}-local.npz")
        ev, k, rev, start, keep, p = [pred[x] for x in ("ev", "k", "rev", "start", "keep", "sequence")]
        top = np.lexsort((k, -p, rev))[start]
        call = keep & (p[top] >= 0.2)
        a = z["reply"][ev[rev], k]
        b = z["incoming"][ev[rev], k]
        reply = np.minimum.reduceat(a, start)
        incoming = np.minimum.reduceat(b, start)
        correct = (reply < incoming) & (a[top] == reply)
        wrong = (reply < incoming) & ~correct
        lost = incoming < reply
        tie = (incoming == reply) & (reply < 33)
        neither = (incoming == 33) & (reply == 33)
        assert (correct.astype(int) + wrong + lost + tie + neither == 1).all()
        any_hit, victim, shooter, pair, continued, duel = flags[ev].T
        groups = dict(
            all=call,
            quiet=~any_hit,
            prior_any=any_hit,
            prior_victim=victim,
            prior_shooter=shooter,
            prior_pair=pair,
            prior_no_pair=any_hit & ~pair,
            only_victim=victim & ~shooter,
            only_shooter=shooter & ~victim,
            neither_involved=any_hit & ~victim & ~shooter,
        )
        for group, mask in groups.items():
            use = mask & call
            if not use.any():
                continue
            no = use & neither
            inc = use & lost
            rows.append(
                dict(
                    split=split,
                    group=group,
                    calls=use.sum(),
                    rounds=np.unique(r[ev[use]]).size,
                    series=d.series.iloc[r[ev[use]]].nunique(),
                    score=p[top[use]].mean(),
                    precision=correct[use].mean(),
                    correct=correct[use].sum(),
                    miss=(~correct[use]).sum(),
                    wrong_helper=wrong[use].sum(),
                    incoming_first=inc.sum(),
                    incoming_top=(inc & (b[top] == incoming)).sum(),
                    later_return=(inc & (reply <= 32)).sum(),
                    tie=tie[use].sum(),
                    no_exchange=no.sum(),
                    no_exchange_short=(no & (z["remaining"][ev] < 32)).sum(),
                    no_exchange_shooter_hits_victim=(no & continued).sum(),
                    no_exchange_victim_hits_shooter=(no & duel).sum(),
                    no_exchange_same_duel=(no & (continued | duel)).sum(),
                )
            )
    out = pd.DataFrame(rows)
    check = pd.read_csv(OUT / "allspace.csv").query("model=='sequence' and scope=='spaced' and level==.2")
    for row in check.itertuples():
        vals = out[(out.split == row.split) & (out.group == "all")].iloc[0]
        assert (vals.calls, vals.correct, vals.miss) == (row.calls, row.hits, row.false_calls)
    out.to_csv(OUT / "allmiss.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
