"""Development labels for a first directed firearm hit and the ensuing two seconds."""

import numpy as np
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclaserelayweight16 import store


def labels(r, live, responders=None):
    with np.load(store("grid")) as n:
        np.testing.assert_array_equal(n["r"], r)
        tick = n["tick"]
    return from_events(r, live, tick, events(), responders)


def from_events(r, live, tick, bank, responders=None):
    rr, t, a, v, gun, kind, hp = bank
    legal = (a >= 0) & (a < 10) & (v >= 0) & (v < 10) & (a // 5 != v // 5) & (gun == 1)
    hit = legal & (kind == 0) & (hp > 0)
    kill = legal & (kind == 1)
    index = np.flatnonzero(hit | kill)
    index = index[np.lexsort((t[index], rr[index]))]
    out = np.zeros((len(r), 51, 4), "f")
    distinct = set()
    for rid in np.unique(r):
        ids = index[np.searchsorted(rr[index], rid) : np.searchsorted(rr[index], rid + 1)]
        hits = ids[hit[ids]]
        for i in np.flatnonzero(r == rid):
            start = tick[i]
            ix = hits[np.searchsorted(t[hits], start, "right") : np.searchsorted(t[hits], start + 128, "right")]
            if not len(ix):
                out[i, 50, 0] = 1
                continue
            when = t[ix[0]]
            pairs = np.unique(np.c_[a[ix[t[ix] == when]], v[ix[t[ix] == when]]], axis=0)
            seq = ids[(t[ids] >= when) & (t[ids] <= when + 128)]
            for shooter, victim in pairs:
                assert live[i, shooter] and live[i, victim]
                edge = 5 * shooter + victim % 5
                dead = seq[kill[seq] & (a[seq] == shooter) & (v[seq] == victim)]
                mates = seq[(v[seq] == shooter) & (a[seq] != victim) & (t[seq] > when)]
                help_hit = hit[mates].any()
                trade = len(dead) > 0 and (kill[mates] & (t[mates] > t[dead[0]])).any()
                if responders is not None and len(pairs) == 1:
                    helpers = a[mates[hit[mates]]]
                    returns = a[mates[kill[mates] & (t[mates] > t[dead[0]])]] if len(dead) else []
                    responders.append((i, when - start, shooter, victim, helpers, returns))
                distinct.add((rid, when, shooter, victim, help_hit, len(dead) > 0, trade))
                out[i, edge] = [1 / len(pairs), help_hit, len(dead) > 0, trade]
    np.testing.assert_allclose(out[:, :, 0].sum(1), 1)
    print(
        "no hit, ties, weighted help kill trade",
        out[:, 50, 0].sum(),
        ((out[:, :, 0] > 0).sum(1) > 1).sum(),
        (out[:, :, :1] * out[:, :, 1:]).sum((0, 1)),
        flush=True,
    )
    print("distinct hit, support, kill and trade", len(distinct), np.array(list(distinct))[:, 4:].sum(0))
    return out


if __name__ == "__main__":
    with np.load(store("grid")) as n:
        labels(n["r"], n["x"][:, -1, :, 0] > 0)
