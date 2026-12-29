"""Who deals first opposing gun damage after +32? Development spectator only."""

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldlandmark16 import measure
from worldteamtrade16 import OUT, events, fire, joint, main, rotate, tempo


def label(frame, stop):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    truth = np.full(len(frame), 10)
    lead = np.zeros(len(frame), int)
    ties = 0
    for i, (r, t, plant) in enumerate(zip(frame.trigger_row, frame.trigger_tick, frame.trigger_plant, strict=True)):
        l, h = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, s, v, gun, kind, dmg = log[l:h].T
        dt = tick - t
        ok = (
            (dt > 32)
            & (dt <= 64)
            & (dt <= stop[i])
            & (tick < plant)
            & (kind == 0)
            & (gun == 1)
            & (dmg > 0)
            & (s >= 0)
            & (s < 10)
            & (v >= 0)
            & (v < 10)
            & (s // 5 != v // 5)
        )
        if ok.any():
            when = dt[ok].min()
            actors = np.unique(s[ok & (dt == when)])
            if len(actors) > 1:
                ties += 1
                continue
            truth[i] = actors[0]
            lead[i] = when - 32
    print("actors/tied", (truth < 10).sum(), ties, flush=True)
    return truth, lead


def run(frame, k, stop, g, a, truth, models, now, age, start, mid, *, audit=None):
    y, lead = label(frame, stop)
    n = len(frame)
    live = now[:, :, 5] > 0
    event = y < 10
    assert live[np.where(event)[0], y[event]].all()
    r, i = np.where(live)
    peer = rotate(live)[r, i]
    assert live[r, peer].all()
    shots, hp = events(frame, fire(frame))
    wall, smoke = rays(frame, now, age / 64)
    team = np.arange(10) // 5
    ready = wall & ~smoke & (now[:, :, 14, None] < 0.1) & (team[:, None] != team[None, :])
    aim = np.exp(-degrees(now) / 16) * ready

    def pool(v):
        return v.max(2)[r, i]

    base = np.c_[
        np.ones(len(i)),
        i == k[r],
        i // 5 != k[r] // 5,
        i >= 5,
        now[r, i, 5] / 100,
        now[r, i, 14] / 3,
        tempo(shots)[r, i],
        hp.sum(2)[r, i],
        hp.sum(1)[r, i],
        pool(ready),
        pool(aim),
        pool(aim.transpose(0, 2, 1)),
    ]
    mark = measure(frame, now, history=(start, mid))
    current = np.c_[base, mark[r, i, 0]]

    def extra(slot):
        return np.c_[current, mark[r, slot, 1:]]

    bank = dict(base=base, current=current, history=extra(i), peer=extra(peer))
    if audit is not None:
        return audit(frame, r, i, y, lead, bank)
    refs = dict(base="base", current="base", history="current", peer="history")
    series = frame.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(frame["map"], return_inverse=True)[1])]:
        losses = {}
        for name, x in bank.items():
            p = joint(x, r, i, y, series, fold)
            loss = -np.log(p[np.arange(n), y])
            losses[name] = loss
            sums = np.bincount(ids, weights=loss - losses[refs[name]])
            lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
            who = p[:, :10].argmax(1)
            correct = who == y
            q = p[:, :10].max(1)
            for threshold in (0.25, 0.5, 0.7):
                call = q >= threshold
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        ref=refs[name],
                        n=n,
                        events=event.sum(),
                        nll=loss.mean(),
                        delta=(loss - losses[refs[name]]).mean(),
                        low=lo,
                        high=hi,
                        brier=((1 - p[:, 10] - event) ** 2).mean(),
                        top=correct.sum(),
                        threshold=threshold,
                        calls=call.sum(),
                        expected=q[call].sum(),
                        false=(call & ~correct).sum(),
                        quarter=(call & correct & (lead >= 16)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldhold16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True, with_history=True)
