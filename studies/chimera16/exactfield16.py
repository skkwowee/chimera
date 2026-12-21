"""Landmarks through one second of the 5v4. Score through two and five seconds.

Keep a scene if the same nine remain alive at the prediction tick.
History is sampled on or before that tick. The label is the first later
death by a unique opposing firearm, separated by the shooter's role.
Ties and other first causes have no qualifying event. Never drop short
or tied future sequences. Include recent emitted shots, steps, damage
and movement of all nine survivors.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcorner16 import paths
from gapliveview16 import flash_estimate
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays


def timeline(r, tick, age):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    result = np.full((len(r), 3), -1, int)
    events = np.zeros((len(r), 2, 10, 4), int)
    dying = np.full((len(r), 10), 321, int)
    for p, (key, t, a) in enumerate(zip(r, tick, age, strict=True)):
        l, h = np.searchsorted(log[:, 0], [key, key + 1])
        _, time, i, j, gun, kind, dmg = log[l:h].T
        lag = time - t
        foe = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        dead = np.flatnonzero((kind == 1) & (lag > 0) & (lag <= 320))
        dying[p, j[dead]] = lag[dead]
        if len(dead):
            e = dead[0]
            assert lag[e] > a
            if gun[e] and foe[e] and (len(dead) < 2 or lag[dead[1]] > lag[e]):
                result[p] = i[e], j[e], lag[e]
        for b in (0, 1):
            u = (lag <= a - 32 * b) & (lag > a - 32 * b - 32)
            hit = u & foe & (gun > 0) & (kind == 0) & (dmg > 0)
            for c, slot in enumerate((i[u & (kind == 2) & (gun > 0)], i[u & (kind == 3)], i[hit], j[hit])):
                np.add.at(events[p, b, :, c], slot[slot >= 0], 1)
    return result, events, dying


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "exactgrid-local.npz") as z:
        data = dict(z)
    x = data["x"]
    offsets = data["offsets"]
    times = np.array([0, 16, 32, 64])
    idx = np.searchsorted(offsets, times)
    assert (offsets[idx] == times).all()
    g, h = np.where((x[..., 5][:, idx] > 0).sum(2) == 9)
    age = times[h]
    r, tick, k, v, clock = [data[key][g] for key in ("r", "tick", "killer", "victim", "clock")]
    now = x[g, idx[h]].copy()
    hp = now[:, :, 5]
    np.testing.assert_array_equal(hp > 0, np.arange(10) != v[:, None])
    past = x[g, np.searchsorted(offsets, [-16, 0, 16, 32])[h]].copy()
    past = np.where(past[:, :, 5:6] > 0, past, now)
    # From +32 to +64 the gap is half a second. Use its mean velocity.
    late = age == 64
    past[late, :, :3] = (past[late, :, :3] + now[late, :, :3]) * 0.5
    flash = flash_estimate(x[:, :, :, 14], -offsets)[g, idx[h]]
    tags, cues, dying = timeline(r, tick, age)
    meta = d.iloc[r].reset_index(drop=True)
    wall, smoke = rays(meta, now, clock + age / 64)
    angle = degrees(now)
    e, i, j, options = paths(meta, now, past)
    assert (np.bincount(e) == 40).all()
    np.savez_compressed(
        OUT / "exactfield-local.npz",
        r=r,
        tick=tick,
        g=g,
        age=age,
        k=k,
        v=v,
        clock=clock + age / 64,
        now=now,
        past=past,
        wall=wall,
        smoke=smoke,
        angle=angle,
        flash=flash,
        tags=tags,
        cues=cues,
        dying=dying,
        e=e,
        i=i,
        j=j,
        options=options,
    )
    rows = []
    for split, m in (("core", r < n), ("extra", r >= n)):
        for t in times:
            for limit in (128, 320):
                use = m & (age == t)
                live = use & (tags[:, 2] > 0) & (tags[:, 2] <= limit)
                a, b, _ = tags.T
                repeat = live & (a == k)
                trade = live & (b == k)
                ally = live & (a != k) & (a // 5 == k // 5)
                other = live & (b != k) & (a // 5 != k // 5)
                assert (repeat | trade | ally | other).sum() == live.sum()
                rows.append(
                    dict(
                        split=split,
                        age=t,
                        end=limit,
                        n=use.sum(),
                        second=live.sum(),
                        repeat=repeat.sum(),
                        trade=trade.sum(),
                        ally=ally.sum(),
                        other=other.sum(),
                        quiet=(use & ~cues[:, 0, :, 0].any(1)).sum(),
                    )
                )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "exactfield.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
