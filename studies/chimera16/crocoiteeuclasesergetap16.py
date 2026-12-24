"""First defuse attempt, CT starts and opposing fire after each opening."""

import numpy as np
from crocoiteeuclasebatisteturn16 import death_time
from crocoiteeuclasesergefit16 import data, read, spool, store, voile
from crocoiteeuclasespoolfield16 import hits
from fuseclock16 import rounds


def main():
    _, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    r = o["r"][ix]
    tick = o["tick"][ix]
    slot = np.full(len(ix), -1)
    dt = np.full(len(ix), 9999)
    for rnd, start, _, x, _ in rounds(d):
        ids = np.flatnonzero(r == rnd)
        if not len(ids):
            continue
        active = (x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)
        at = np.flatnonzero(active.any(1))
        if len(at):
            assert (tick[ids] < start + at[0]).all()
            dt[ids] = start + at[0] - tick[ids]
            slot[ids] = 5 + active[at[0]].argmax()
    live = o["live"][ix]
    assert live[np.flatnonzero(slot >= 0), slot[slot >= 0]].all()
    h, a, b = np.where(live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] < 5) & (np.arange(10) >= 5))
    hit = hits(o, ix[h], a, b)[1]
    i, j = np.where(live)
    death = death_time(o, ix[i], j)
    first = np.full(len(ix), 9999)
    np.minimum.at(first, i, death)
    np.savez(store("tap"), dt=dt, slot=slot, h=h, a=a, b=b, hit=hit, first=first)


if __name__ == "__main__":
    main()
