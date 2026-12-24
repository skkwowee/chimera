"""Match Voile's first unique directed opposing firearm death among live edges."""

import numpy as np
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclasesergegrid16 import read, weave
from crocoiteeuclasevoilefuture16 import OUT, spool
from crocoiteeuclasevoilefuture16 import store as voile


def store(k):
    return OUT / ("crocoiteeuclasechallis" + k + "-local.npz")


def labels(r, tick, i, a, b):
    rr, t, actor, victim, gun, kind, _ = events()
    ok = (actor >= 0) & (actor < 10) & (victim >= 0) & (victim < 10) & (kind == 1) & (gun == 1)

    def key(r, p, q, t):
        return (r.astype(np.int64) * 100 + p * 10 + q) * 10**7 + t

    bank = np.sort(key(rr, actor, victim, t)[ok])
    now = key(r[i], a, b, tick[i])
    dt = (np.r_[bank, 10**17][np.searchsorted(bank, now, "right")] - now).clip(max=9999)
    first = np.full(len(r), 9999)
    np.minimum.at(first, i, dt)
    cand = (dt == first[i]) & (dt <= 128)
    yes = cand & (np.bincount(i, cand, minlength=len(r))[i] == 1)
    return yes, first


def main():
    o = read("data", spool)
    g = read("grid", voile)
    ix = g["ix"]
    test, _ = labels(o["r"][ix], o["tick"][ix], g["h"], g["a"], g["b"])
    np.testing.assert_array_equal(test, read("race", voile)["y"][:, 2])
    a = read("data", weave)
    i = a["i"]
    mark, delay = labels(a["r"], a["tick"], i, a["u"], a["v"])
    who = np.full(len(delay), -1)
    who[i[mark]] = a["v"][mark]
    np.testing.assert_array_equal(who[a["yes"]], a["victim"][a["yes"]])
    print(len(delay), sum(a["yes"]), sum(mark), sum((who >= 0) & ~a["yes"]))
    np.savez(store("label"), victim=who, delay=delay)


if __name__ == "__main__":
    main()
