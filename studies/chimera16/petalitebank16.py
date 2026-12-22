"""Petalite. Who takes the next hit and who answers the attacker?

Each living player has a separate clock on every distinct Danburite
preplant pause. Find their first cross-team gun HP in the next five
seconds. Ambiguous shooters on the same tick count as unresolved.
A reply is the first other teammate to deal gun HP to that attacker
strictly later and within 96 ticks, even if a plant intervenes. Split
credit on simultaneous replies. Record survival of the injured player
through that window and a gun trade on a lethal opening hit. No future
information affects selection. Early round endings count as observed
up to the end. Development only. Slot order T then CT.
"""

import numpy as np
from danburitescore16 import OUT, setup

FILE = OUT / "petalitebank-labels-local.npz"
BINS = [31, 63, 160, 320]
TASK = ("hit", "help", "alone", "late", "late_alone", "live_help", "down", "trade")


def build():
    z, b, u, _, _ = setup()
    r = z["r"][u]
    t = z["tick"][u]
    live = b["live"]
    allied = live.reshape(-1, 2, 5).sum(2).repeat(5, 1)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(u)
    lag, delay, death, gunback = np.full((4, n, 10), 999)
    shooter, killer = np.full((2, n, 10), 10)
    helper = np.zeros((n, 10, 5), bool)
    tie = np.zeros((n, 10), bool)
    lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
    for i, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, v, gun, kind, hp = log[l:h].T
        dt = tick - t[i]
        active = (dt > 0) & (dt <= 416)
        dead = active & (kind == 1) & (v >= 0)
        duel = active & (v >= 0) & (s >= 0) & (gun == 1) & (v // 5 != s // 5)
        hit = duel & (kind == 0) & (hp > 0)
        lost = duel & dead
        death[i, v[dead]] = dt[dead]
        killer[i, v[lost]] = s[lost]
        for a in np.unique(v[hit & (dt <= 320)]):
            clock = dt[hit & (v == a)].min()
            who = np.unique(s[hit & (v == a) & (dt == clock)])
            if len(who) > 1:
                tie[i, a] = True
                continue
            j = who[0]
            lag[i, a] = clock
            shooter[i, a] = j
            later = (dt > clock) & (dt <= clock + 96) & (v == j) & (s != a)
            if (hit & later).any():
                reply = dt[hit & later].min()
                delay[i, a] = reply - clock
                helper[i, a, s[hit & later & (dt == reply)] % 5] = True
            if (lost & later).any():
                gunback[i, a] = dt[lost & later].min() - clock
    event = lag <= 320
    returned = delay <= 96
    alive = death > lag + 96
    lethal = event & (death == lag) & (killer == shooter)
    late = event & (lag >= 64)
    trade = lethal & (gunback <= 96)
    teams = live.reshape(-1, 2, 5)
    assert not (event & ~live).any()
    assert not (event & ~live[np.arange(n)[:, None], shooter.clip(max=9)]).any()
    assert not (helper.reshape(n, 2, 5, 5) & ~teams[:, :, None, :]).any()
    assert not (returned & (allied < 2)).any()
    print("ties", tie.sum(), "shared replies", (helper.sum(2) > 1).sum(), "trade without HP", (trade & ~returned).sum())
    y = np.stack([event, returned, event & ~returned, late, late & ~returned, returned & alive, lethal, trade], -1)
    print(TASK, y.sum((0, 1)), "eligible", ((allied >= 2) & live).sum(), flush=True)
    return dict(
        u=u,
        live=live,
        eligible=(allied >= 2) & live,
        lag=lag,
        delay=delay,
        death=death,
        gunback=gunback,
        shooter=shooter,
        helper=helper,
        tie=tie,
        y=y,
        win_t=b["win_t"],
        duration=b["duration"],
        plant=b["event"] == 0,
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
