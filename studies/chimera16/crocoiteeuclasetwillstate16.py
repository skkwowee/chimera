"""Label when the next qualifying kill happens and whether it survives the reply window."""

import numpy as np
from crocoiteeuclasehankdistill16 import OUT, data, labels, read, weave
from crocoiteeuclaseplywall16 import store as ply
from crocoiteeuclaseweavedata16 import events


def store(k):
    return OUT / ("crocoiteeuclasetwill" + k + "-local.npz")


def main():
    b, *_ = data()
    h = read("data", weave)
    yes, side, a, j = labels(h)
    r = h["r"]
    n = int(h["size"])
    rr, t, actor, victim, gun, kind, _ = events()

    def key(r, v, t):
        return (r.astype(np.int64) * 10 + v) * 10**7 + t

    ids = np.flatnonzero((kind == 1) & (victim >= 0) & (victim < 10))
    bank = key(rr, victim, t)
    ids = ids[np.argsort(bank[ids])]
    bank = bank[ids]
    start = key(r, a, h["tick"] + h["dt"])
    loc = np.searchsorted(bank, start, "right")
    at = ids[loc.clip(max=len(ids) - 1)]
    dead = (np.r_[bank, 10**17][loc] - start <= 128) & yes
    reply = dead & (gun[at] == 1) & (actor[at] >= 0) & (actor[at] < 10) & (actor[at] // 5 == j // 5) & (actor[at] != j)
    assert (reply[yes & (h["dt"] <= 128)] == (h["reply"][yes & (h["dt"] <= 128)] <= 128)).all()

    ref = read("survive", ply)
    np.testing.assert_array_equal(reply[:n], ref["reply"])
    np.testing.assert_array_equal(dead[:n], ref["dead"])
    early = h["dt"] < 64
    teammate = dead & (actor[at] // 5 == j // 5) & (actor[at] >= 0) & (actor[at] < 10) & (actor[at] != j)
    when = np.where(dead, np.r_[bank, 10**17][loc] - start, 9999)
    order = np.flatnonzero(kind == 1)
    times = np.sort(rr[order].astype(np.int64) * 10**7 + t[order])
    ku = r.astype(np.int64) * 10**7 + h["tick"] + h["dt"]
    left = np.searchsorted(times, ku, "right")
    immediate = reply & (np.r_[times, 10**17][left] == ku + when)
    state = np.where(yes, 1 + (~side).astype(int), 0)
    out = dict(
        state=state,
        early=early,
        reply=reply,
        dead=dead,
        immediate=immediate,
        delay=when,
        responder=np.where(teammate, actor[at], -1),
        a=a,
        v=j,
    )
    for mask in [yes[:n], yes[:n] & early[:n], yes[:n] & ~early[:n]]:
        print(sum(mask), sum(mask & reply[:n]), sum(mask & dead[:n]), sum(mask & immediate[:n]))
    np.savez(store("state"), **out)


if __name__ == "__main__":
    main()
