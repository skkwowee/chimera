"""Unique first-death events. Read at +32 ticks only while no newer death or attempt intervened."""

import numpy as np
from crocoiteeuclasespurdata16 import geometry, resources
from crocoiteeuclaseweavedata16 import OUT, data, folds, read, warp
from crocoiteeuclaseweavedata16 import store as weave
from fuseclock16 import rounds


def store(k):
    return OUT / ("crocoiteeuclasebobbin" + k + "-local.npz")


def main():
    b, d, src, n, *_ = data()
    h = read("data", weave)
    yes = np.flatnonzero(h["yes"])
    key = h["r"][yes].astype(np.int64) * 10**7 + h["tick"][yes] + h["dt"][yes]
    ix = yes[np.unique(key, return_index=True)[1]]
    print("distinct deaths", len(ix), flush=True)
    r = h["r"][ix]
    kill = h["tick"][ix] + h["dt"][ix]
    u = h["actor"][ix]
    v = h["victim"][ix]
    elapsed = np.r_[n["elapsed"], read("expand", warp)["elapsed"]]
    arr = []
    for rnd, start, bomb, x, e in rounds(d):
        active = (x[:, :, 0] > 0) & (x[:, :, 1] > 0)
        first = np.flatnonzero(active[:, 5:].any(1))
        stop = first[0] if len(first) else len(x)
        for m in np.flatnonzero(r == rnd):
            t = kill[m] - start
            end = t + 32
            if end >= stop:
                continue
            assert t >= 32 and x[t - 1, v[m], 0] > 0 and x[t, v[m], 0] == 0
            live = x[end, :, 0] > 0
            if not live[u[m]] or not live[v[m] // 5 * 5 : v[m] // 5 * 5 + 5].any():
                continue
            if not np.array_equal(live, x[t, :, 0] > 0):
                continue
            future = end + np.arange(1, 129)
            valid = future < len(x)
            later = x[future.clip(max=len(x) - 1)].copy()
            later[~valid] = 0
            arr.append(
                dict(
                    r=rnd,
                    src=h["src"][ix[m]],
                    core=ix[m] < int(h["size"]),
                    tick=start + end,
                    elapsed=elapsed[ix[m]] + h["dt"][ix[m]] + 32,
                    age=end,
                    bomb=bomb,
                    u=u[m],
                    v=v[m],
                    x=x[t - 32 : end + 1],
                    cue=e[t - 32 : end + 1, :][:, :, [4, 6]],
                    later=later,
                    valid=valid,
                    tap=stop - end if len(first) else 9999,
                    who=5 + active[stop, 5:].argmax() if len(first) else -1,
                )
            )
    o = {k: np.array([a[k] for a in arr]) for k in arr[0]}
    live = o["x"][:, -1, :, 0] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    print(
        "reads,core,rounds,ct losses,ct multi,tap4",
        len(arr),
        sum(o["core"]),
        len(np.unique(o["r"])),
        sum(o["v"] >= 5),
        sum((o["v"] >= 5) & (count[:, 1] >= 2)),
        sum(o["tap"] <= 256),
        flush=True,
    )
    kit, gear = resources(d, o, live)
    prior = dict(o, tick=o["tick"] - 33, elapsed=o["elapsed"] - 33, age=o["age"] - 33)
    before, _ = resources(d, prior, o["x"][:, 31, :, 0] > 0)
    _, path, _ = geometry(d, o["r"], o["x"][:, [31, 64], :, 2:5], o["bomb"])
    for _k, tr, te in folds(b, o["src"]):
        for j, mask in enumerate(tr):
            assert not np.intersect1d(o["r"][mask], o["r"][te == j]).size
    np.savez(
        store("data"),
        **o,
        live=live,
        count=count,
        kit=kit,
        gear=gear,
        before=before,
        path=path,
        win=d.win.to_numpy()[o["r"]],
    )


if __name__ == "__main__":
    main()
