"""Xylia. Temporal reaction labels, development spectator study.

From impact sample every quarter second for two seconds. For each
actor pick the first opponent with an estimated screen appearance in
either direction, excluding pairs already on either screen at impact.
Break simultaneous opponents by smallest off-axis angle among visible
directions, then enemy slot. The cue can be one-sided. Other fights
can intervene. Classify personal fire before incoming enemy gun HP
(ties count as firing), hurt first, or neither in the next half second
including this sample. Also label whether the player gains the kill
over that particular opponent, dies, or neither through +192. A kill
then death is separate. Demos cannot prove perception or reaction.
Every derived array in this file is a target or an audit, never input.
"""

import numpy as np
from history16 import OUT, development
from refugegrid16 import read
from salalbank16 import FILE, geometry
from willowfinbank16 import BANK, REV, K, V

LABEL = OUT / "xylialabel-local.npz"
TIMES = np.arange(16, 129, 16)


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        gun = f["gun"]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(t["e"])
    z = read()
    row = np.arange(n)
    for k, v in (("r", "r"), ("clock", "tick")):
        np.testing.assert_array_equal(t[k], z[v][t["e"]])
    off = np.searchsorted(z["off"], TIMES)
    np.testing.assert_array_equal(z["off"][off], TIMES)
    v = z["x"][t["e"][:, None, None], off[None, :, None], t["order"][:, None, :]]
    when = (t["clock"] - z["start"][t["e"]])[:, None] + TIMES
    geom = geometry(d, v, t["r"], when / 64)
    direct = geom[:, :, V, K, 3] > 0
    reverse = direct[:, :, REV]
    side = direct.astype(int) + 2 * reverse
    prior = t["geom"][:, 3, V, K, 3] > 0
    open0 = prior | prior[:, REV]
    ok = t["live"][:, V] & t["live"][:, K] & ~open0
    valid = (side > 0) & ok[:, None]
    assert not (valid & (t["dt"][:, None, V] <= TIMES[None, :, None])).any()
    angle = geom[:, :, V, K, 6]
    weight = np.maximum(angle, angle[:, :, REV])
    ranked = (valid * (1 + weight + 2 * np.arange(8, 0, -1)[None, :, None])).reshape(n, 8, 10, 5)
    rank = ranked.transpose(0, 2, 1, 3).reshape(n, 10, -1)
    choice = rank.argmax(-1)
    yes = rank.max(-1) > 0
    actor = np.arange(10)[None]
    edge = actor * 5 + choice % 5
    dt = np.where(yes, TIMES[choice // 5], 999)
    opp = np.where(yes, choice % 5, 5)
    status = np.where(yes, side[row[:, None], choice // 5, edge] - 1, 3)
    fire = np.full((n, 10), 999, dtype=int)
    hurt = fire.copy()
    lo, hi = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, weapon, kind, hp = ev[l:h].T
        delay = tick - t["clock"][b]
        use = (weapon > 0) & (i >= 0) & (delay >= 16) & (delay < 160)
        for y, a, good in [(fire, i, kind == 2), (hurt, j, (kind == 0) & (hp > 0) & (j >= 0) & (i // 5 != j // 5))]:
            k = use & good
            slot = t["order"][b, a[k]]
            gap = delay[k] - dt[b, slot]
            np.minimum.at(y[b], slot, np.where((gap >= 0) & (gap < 32), gap, 999))
    turn = np.where(yes, np.where(np.minimum(fire, hurt) == 999, 2, (hurt < fire).astype(int)), 3)
    kill = gun[row[:, None], REV[edge]]
    made = (kill >= dt) & (kill <= 192)
    dead = t["dt"] <= 192
    fate = np.where(yes, made.astype(int) + 2 * dead, 4)
    print("eligible, contacts", ok.reshape(n, 10, 5).any(-1).sum(), yes.sum())
    print("side, turn, fate", np.bincount(status.ravel()), np.bincount(turn.ravel()), np.bincount(fate.ravel()))
    print("late", (yes & (dt >= 64)).sum())
    fields = dict(e=t["e"], dt=dt, opp=opp, status=status, turn=turn, fate=fate, fire=fire, hurt=hurt, ok=ok)
    if LABEL.exists():
        with np.load(LABEL) as f:
            for key, val in fields.items():
                np.testing.assert_array_equal(val, f[key])
    else:
        np.savez(LABEL, **fields)


if __name__ == "__main__":
    main()
