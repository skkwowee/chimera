"""Fixed observation delays with past-only contact refresh and subsequent net-kill labels."""

import numpy as np
from crocoiteeuclasecordalert16 import events
from crocoiteeuclasedriftdata16 import load, store

DELAYS = (64, 96, 192, 320)
WINDOWS = (96, 192, 320)


def main():
    b, z, _, _ = load()
    with np.load(store("data")) as f:
        keep = f["keep"]
    lag = events(b, z) - 32
    s = b["s"]
    r = z["r"][s].astype(np.int64)
    t = z["t"][s]
    key = r * 10**7 + t
    q = np.flatnonzero(keep)
    q = q[np.argsort(key[q])]
    assert (np.diff(key[q]) > 0).all()
    out = dict(lag=lag)
    for delay in DELAYS:
        k = str(delay) + "_"
        eligible = keep & (z["remaining"][s] > 32 + delay) & (z["plant"][s] > t + 32 + delay)
        new = q[np.searchsorted(key[q], key + delay, "right") - 1]
        new = np.where(eligible, new, np.arange(len(s)))
        assert np.array_equal(r[new], r)
        assert ((t[new] >= t) & (t[new] <= t + delay)).all()
        for split in ("strict", "teams", "maps"):
            assert np.array_equal(b[split + "_te"], b[split + "_te"][:, new])
        age = t + delay - t[new]
        hit = lag <= delay
        # One count per original live slot. Ignore non-gun causes.
        turn = hit.reshape(-1, 2, 5).sum(2)
        recent = ((lag <= delay) & (lag > delay - 32)).reshape(-1, 2, 5).sum(2)
        last = np.where(hit, lag, 0).max(1)
        clock = np.c_[turn, recent, last / delay, age / delay, (age < delay)]
        label = []
        for horizon in WINDOWS:
            loss = (lag > delay) & (lag <= delay + horizon)
            label.append(loss[:, 5:].sum(1) - loss[:, :5].sum(1))
        out.update(
            {
                k + "live": eligible,
                k + "new": new,
                k + "age": age,
                k + "clock": clock,
                k + "net": np.column_stack(label),
            }
        )
        print(delay, eligible.sum(), (eligible & (age < delay)).sum(), (eligible & (age < delay) & (age <= 32)).sum())
    np.savez(store("clock"), **out)


if __name__ == "__main__":
    main()
