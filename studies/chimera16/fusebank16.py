"""Which postplant cutoffs support an economic forecast?
Limit to regulation, away from a side switch and before match point for
either team. Derive eligibility from the scoreboard before this round.
Exclude one missing boundary and one incomplete starting roster.
Only completed prior rounds determine the score and history features.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def scoreboard(d):
    scores = np.zeros((len(d), 2), int)
    streak = np.zeros_like(scores)
    follow = np.full(len(d), -1, int)
    for _, group in d.groupby(["series", "demo"]):
        wins = np.zeros(2, int)
        runs = np.zeros(2, int)
        previous = None
        for k, frame in group.groupby("round"):
            if k > 24:
                break
            if k == 13:
                wins = wins[::-1].copy()
                runs[:] = 0
            elif previous is not None:
                follow[previous] = frame.index.min()
            assert wins.sum() == k - 1
            scores[frame.index] = wins
            streak[frame.index] = runs
            who = int(frame.win.iloc[0])
            assert (frame.win == who).all() and who in [0, 1]
            wins[who] += 1
            runs[who] += 1
            runs[1 - who] = 0
            previous = frame.index
    return scores, streak, follow


def eligible(d, r):
    score, streak, follow = scoreboard(d)
    rnd = d["round"].to_numpy()[r]
    ok = (rnd < 24) & (rnd != 12) & (score[r].max(1) < 12)
    assert (follow[r[ok]] >= 0).all()
    return ok, score[r], streak[r], follow[r]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "fusepulse-local.npz") as z:
        r, tick, age, live = [z[k] for k in ("r", "tick", "age", "live")]
    ok, score, streak, following = eligible(d, r)
    with np.load(OUT / "fuseload-labels-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        known, opening, buy = z["known"], z["opening"], z["buy"]
    idx = ok & known & (opening[:, :, 0] > 0).all(1)
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")
    observed = freeze[following[idx], 0]
    np.testing.assert_array_equal(buy[idx, :, :3], observed[:, :, [0, 3, 2]])
    np.testing.assert_array_equal(buy[idx, :, 3:], observed[:, :, 12:16])
    assert (opening[idx, :, 0] > 0).all()
    # Repeated observations use one identical follow-up. A dead player
    # cannot carry a primary weapon over from an earlier landmark.
    carried = opening[:, :, 2] > 2000
    assert not (carried[idx] & ~live[idx]).any()
    rows = []
    for split, use in (("core", r < n), ("extra", r >= n)):
        for scope, sel in (("all", use), ("scheduled", use & ok), ("verified", use & idx)):
            m = sel & idx
            first = m & ~pd.Series(r).duplicated().to_numpy()
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    n=sel.sum(),
                    rounds=len(np.unique(r[sel])),
                    unique_with_labels=first.sum(),
                    ct_now=(1 - d.win.to_numpy()[r[first]]).sum(),
                    ct_next=(1 - d.win.to_numpy()[following[first]]).sum(),
                    preserved=carried[first, 5:].sum(),
                    ct_start=opening[first, 5:, 2].sum(1).mean(),
                    ct_freeze=buy[first, 5:, 2].sum(1).mean(),
                )
            )
    win = 1 - d.win.to_numpy()[following[idx]]
    np.savez_compressed(
        OUT / "fusebank-local.npz",
        r=r[idx],
        tick=tick[idx],
        age=age[idx],
        ix=np.flatnonzero(idx),
        score=score[idx],
        streak=streak[idx],
        following=following[idx],
        win=win,
    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusebank.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
