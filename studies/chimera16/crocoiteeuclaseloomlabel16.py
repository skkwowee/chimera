"""Identify the first death on each side and a unique first-kill landmark for every grid round."""

import numpy as np
from crocoiteeuclasevanesector16 import OUT, data


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def events():
    with np.load(OUT / "popfire-local.npz") as z:
        return z["events"].astype(np.int64).T


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rr, t, g, v, gun, kind, damage = events()
    valid = (kind == 1) & (v >= 0) & (v < 10)

    def key(r, t, v):
        return (100 * r.astype(np.int64) + v) * 10**7 + t

    keys = key(rr, t, v)
    idx = np.flatnonzero(valid)
    idx = idx[np.argsort(keys[idx])]
    delay = f["delay"].reshape(-1, 2, 5)
    dt = delay.min(2)
    victim = delay.argmin(2) + np.array([0, 5])
    when = n["tick"][:, None] + dt
    desired = key(r[:, None], when, victim)
    left = np.searchsorted(keys[idx], desired)
    unique = (np.searchsorted(keys[idx], desired, "right") - left) == 1
    assert unique[dt <= 128].all()
    loc = idx[left.clip(max=len(idx) - 1)]
    actor = g[loc]
    legal = unique & (gun[loc] == 1) & (actor >= 0) & (actor < 10) & (actor // 5 != victim // 5)
    tie = (delay == dt[:, :, None]).sum(2) > 1
    both = dt.max(1) <= 128
    ordered = both & ~tie.any(1) & (dt[:, 0] != dt[:, 1])
    good = ordered & legal.all(1)
    m = np.arange(len(r))
    first = dt.argmin(1)
    j = actor[m, first]
    h = victim[m, first]
    step = dt.min(1)
    linked = good & (j == victim[m, 1 - first]) & (actor[m, 1 - first] != h)
    unlinked = good & (j != victim[m, 1 - first])
    print(len(r), both.sum(), ordered.sum(), linked.sum(), unlinked.sum())
    for flag in [linked, unlinked]:
        print(len(np.unique(np.c_[r, when, victim][flag], axis=0)))
    ok = (step <= 128) & legal[m, first] & ~tie[m, first] & (dt[:, 0] != dt[:, 1])
    use = np.flatnonzero(ok)
    uid = key(r, n["tick"] + step, h)
    use = use[np.argsort(n["tick"][use], kind="stable")]
    i = use[np.unique(uid[use], return_index=True)[1]]
    assert f["live"][i, j[i]].all()
    print(len(i), len(np.unique(r[i])))
    np.savez(
        store("label"),
        i=i,
        j=j[i],
        h=h[i],
        dt=step[i],
        linked=linked,
        unlinked=unlinked,
        both=both,
        ordered=ordered,
        step=step,
        first=first,
    )


if __name__ == "__main__":
    main()
