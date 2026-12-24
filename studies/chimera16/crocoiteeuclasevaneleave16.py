"""An actor leaves the initial aim cone. Is a live teammate already or newly aligned?"""

import numpy as np
from crocoiteeuclasequiverally16 import next_damage
from crocoiteeuclaserelaypair16 import axis, project
from crocoiteeuclasevanesector16 import data, read, relay, store, wrap


def frozen(x, i, j, h):
    delta = x[i, h, 2:5] - x[i, j, 2:5]
    delta[:, 2] += 45 - 14 * x[i, h, 7] - 64 + 18 * x[i, j, 7]
    return delta / np.linalg.norm(delta, axis=1).clip(1)[:, None]


def when(mask):
    return np.where(mask.any(1), 8 * (mask.argmax(1) + 1), 9999)


def main():
    b, d, src, n, f, a, count, route = data()
    r = read("ray", relay)
    live = f["live"]
    x = n["x"][:, -1].astype(float)
    slot = np.arange(10)
    legal = live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    angle = np.where(legal, r["angle0"], 999)
    target = angle.argmin(2)
    i, j = np.where(live & (angle.min(2) <= 15) & (count[:, slot // 5] >= 2))
    h = target[i, j]
    future = n["future"].astype(float)
    at = future[i, :, j]
    valid = (at[:, :, 0] > 0) & (future[i, :, h, 0] > 0)
    error = project(axis(at), frozen(x, i, j, h)[:, None])
    yaw = wrap(at[:, :, 5] - x[i, j, 5, None])
    moved = project(axis(at), axis(x[i, j, None]))
    off = valid & (error > 20) & (moved >= 15)
    leave = when(off)
    t = off.argmax(1)
    rows = np.arange(len(i))
    now = r["angle0"]
    # First departure only. A new teammate must enter after starting outside.
    mate = (j[:, None] // 5) * 5 + np.arange(5)
    friend = live[i[:, None], mate] & (mate != j[:, None])
    prior = friend & (now[i[:, None], mate, h[:, None]] <= 15)
    z, mm = np.where(friend)
    m = mate[z, mm]
    team = future[i[z], :, m]
    aim = project(axis(team), frozen(x, i[z], m, h[z])[:, None])
    on = (team[:, :, 0] > 0) & (aim <= 15)
    takeover = np.zeros_like(friend)
    takeover[z, mm] = on[np.arange(len(z)), t[z]] & (leave[z] < 9999)
    newcomer = takeover & ~prior
    delayed = np.full(len(i), 9999)
    eligible = on & off[z] & (np.arange(8) > t[z, None]) & ~prior[z, mm, None] & ~takeover[z, mm, None]
    np.minimum.at(delayed, z, when(eligible))
    held = takeover.any(1)
    fresh = newcomer.any(1)
    gap = (leave < 9999) & ~held
    visible = r["wall0"][i, j, h] & ~r["smoke0"][i, j, h]
    hit = next_damage(n, i, h, j)
    defender = next_damage(n, i, j, h)
    # Join a distinct, previously hidden direction with a report.
    s = read("sector", store)
    p = read("pair", relay)

    def flags(mask):
        result = np.zeros((len(live), 10, 10), bool)
        result[s["i"], s["j"], s["h"]] = mask
        result[i, j, h] = False
        return result[i, j]

    cue = flags(p["step"][s["ix"]] | p["fire"][s["ix"]])
    side = np.zeros((len(live), 10, 10), int)
    side[s["i"], s["j"], s["h"]] = s["sign"]
    directed = (cue & (side[i, j] == np.sign(yaw[rows, t])[:, None])).any(1) & (leave < 9999)
    print(
        len(i),
        visible.sum(),
        (leave < 9999).sum(),
        held.sum(),
        fresh.sum(),
        gap.sum(),
        (gap & (delayed < 9999)).sum(),
        directed.sum(),
    )
    assert not (gap & fresh).any()
    np.savez(
        store("leave"),
        i=i,
        j=j,
        h=h,
        leave=leave,
        held=held,
        prior=prior.any(1),
        fresh=fresh,
        gap=gap,
        visible=visible,
        hit=hit,
        defender=defender,
        delayed=delayed,
        cue=cue,
        directed=directed,
        mate=mate,
        friend=friend,
        helper=np.where(fresh, mate[rows, newcomer.argmax(1)], -1),
    )


if __name__ == "__main__":
    main()
