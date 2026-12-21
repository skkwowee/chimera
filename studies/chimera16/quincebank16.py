"""Quince. For each of ten players, who could they fight after a quiet second?

Development labels only. Preserve Pecan's exact gate, death and first
damage. For an actor with no personal discharge, opposing firearm damage
or death through tick 64, label the first opposing gun HP in 65..320.
Order ties by outgoing first then lower opponent slot. A response deals
gun damage back within 64 ticks, strictly after first HP, by +5s.
Check both players' survival at +5s. A paired trade requires the earlier
death to be a gun kill by the other duelist and a different teammate of
the victim to kill that killer by gun within two seconds, by +5s,
surviving the tick. Other mutual deaths remain separate. Short rounds
are kept. No event by the end of the window counts as no event.
"""

import numpy as np
from cedarview16 import events
from history16 import OUT, development
from irokobank16 import BANK
from merantibank16 import FILE as MERANTI
from pecanbank16 import FILE as PECAN

FILE = OUT / "quincebank-local.npz"


def main():
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "g", "live", "when", "clock", "won")}
    with np.load(PECAN) as f:
        np.testing.assert_array_equal(f["r"], t["r"])
        phase, probe, hit = (f[k] for k in ("phase", "outcome", "hit"))
    with np.load(MERANTI) as f:
        np.testing.assert_array_equal(f["r"], t["r"])
        lag = f["lag"]
    ev, fall, killer, gun = events(development()[0], None)
    r = t["g"]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    link = np.full((*lag.shape, 5, 2), 999)
    shot = np.full_like(lag, 999)
    reply = np.full_like(lag, 999)
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, fire, kind, amount = ev[l:h].T
        dt = tick - t["clock"][b]
        ok = (dt > 0) & (dt <= 320) & (fire == 1) & (i >= 0)
        select = ok & (kind == 2)
        np.minimum.at(shot[b], i[select], dt[select])
        good = ok & (dt > 64) & (kind == 0) & (amount > 0) & (j >= 0) & (i // 5 != j // 5)
        if good.any():
            x, y, z = i[good], j[good], dt[good]
            np.minimum.at(link[b, ..., 0], (x, y % 5), z)
            np.minimum.at(link[b, ..., 1], (y, x % 5), z)
            # A same-tick reply alone is insufficient. Keep later hits.
            picked = link[b].transpose(0, 2, 1).reshape(10, 10).argmin(1)
            for u, v, d in ((x, y, 0), (y, x, 1)):
                first = link[b, v, u % 5, d]
                after = (picked[v] == 5 * d + u % 5) & (z > first) & (z <= first + 64)
                np.minimum.at(reply[b], v[after], z[after])
    np.testing.assert_array_equal(np.where(shot <= 192, shot, 999), t["when"])
    np.testing.assert_array_equal(link.min(2), hit)
    delay = hit.min(2)
    quiet = phase == 0
    active = quiet & (delay < 999)
    partner = link.swapaxes(2, 3).reshape(*lag.shape, 10).argmin(2)
    contact = np.where(active, partner, 10)
    np.testing.assert_array_equal(np.where(active, 1 + contact // 5, 0), np.where(quiet, probe % 3, 0))
    victim = np.arange(10)[None, :]
    enemy = 5 * (1 - victim // 5) + partner % 5
    take = np.arange(len(r))[:, None]
    assert (t["live"][take, enemy][active]).all()
    other = lag[take, enemy]
    assert (np.minimum(lag, other)[active] >= delay[active]).all()
    lead = np.where(lag <= other, victim, enemy)
    last = np.where(lag <= other, enemy, victim)
    early, late = np.minimum(lag, other), np.maximum(lag, other)
    win = killer[r[:, None], last]
    trade = (
        active
        & (late < 999)
        & (late > early)
        & (late <= early + 128)
        & (killer[r[:, None], lead] == last)
        & gun[r[:, None], lead]
        & gun[r[:, None], last]
        & (win >= 0)
        & (win != lead)
        & (win // 5 == lead // 5)
        & (fall[r[:, None], win] > t["clock"][:, None] + late)
    )
    end = np.where(active, (lag < 999).astype(int) + 2 * (other < 999) + trade * (1 + (lag > other)), 0)
    clean = (probe >= 3) & quiet
    alive = t["live"]
    np.testing.assert_array_equal(clean & active, np.isin(end, [1, 3, 4, 5]))
    # Independent check using the reverse direction's first hit,
    # except for ties where a later response may also exist.
    back = link[take, victim, partner % 5, 1 - partner // 5]
    unambiguous = active & (back > delay)
    np.testing.assert_array_equal(reply[unambiguous], np.where(back <= delay + 64, back, 999)[unambiguous])
    answer = active & (reply < 999)
    assert not ((active | answer | clean) & ~alive).any()
    print("first classes", np.bincount(contact[alive]), "deaths", np.bincount(end[active]), "reply", answer.sum())
    print("active", active.sum(), "clean", clean.sum(), "first two", ((delay <= 128) & active).sum())
    np.savez(
        FILE,
        r=t["r"],
        phase=phase,
        shot=shot,
        lag=lag,
        contact=contact,
        delay=delay,
        answer=answer,
        reply=reply,
        end=end,
        clean=clean,
    )


if __name__ == "__main__":
    main()
