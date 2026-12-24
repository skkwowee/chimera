"""As-of risk sets from an opening firearm death through the following second."""

import numpy as np
from crocoiteeuclasebobbindata16 import store as bobbin
from crocoiteeuclasespurdata16 import geometry, resources
from crocoiteeuclaseweavedata16 import OUT, data, folds, read, warp
from crocoiteeuclaseweavedata16 import store as weave
from fuseclock16 import rounds

LAGS = [0, 8, 16, 24, 32, 48, 64]


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, *_ = data()
    h = read("data", weave)
    yes = np.flatnonzero(h["yes"])
    key = h["r"][yes].astype(np.int64) * 10**7 + h["tick"][yes] + h["dt"][yes]
    ix = yes[np.unique(key, return_index=True)[1]]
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
            assert t >= 32 and x[t - 1, v[m], 0] > 0 and x[t, v[m], 0] == 0
            for lag in LAGS:
                end = t + lag
                if end >= stop:
                    break
                live = x[end, :, 0] > 0
                if not live[u[m]] or not live[v[m] // 5 * 5 : v[m] // 5 * 5 + 5].any():
                    break
                if not np.array_equal(live, x[t, :, 0] > 0):
                    break
                frames = np.array([t - 32, t - 8, t, end - 8, end])
                arr.append(
                    dict(
                        event=m,
                        lag=lag,
                        r=rnd,
                        src=h["src"][ix[m]],
                        core=ix[m] < int(h["size"]),
                        tick=start + end,
                        elapsed=elapsed[ix[m]] + h["dt"][ix[m]] + lag,
                        age=end,
                        bomb=bomb,
                        u=u[m],
                        v=v[m],
                        x=x[frames],
                        cue=e[end - 31 : end + 1, :][:, :, [4, 6]],
                        reply=h["reply"][ix[m]],
                        who=h["responder"][ix[m]],
                    )
                )
    o = {k: np.array([a[k] for a in arr]) for k in arr[0]}
    live = o["x"][:, -1, :, 0] > 0
    assert (o["reply"] > o["lag"]).all()
    for lag in LAGS:
        keep = o["lag"] == lag
        print(lag, keep.sum(), sum(keep & o["core"]), sum(keep & o["core"] & (o["reply"] <= 128)), flush=True)
    kit, gear = resources(d, o, live)
    _, path, _ = geometry(d, o["r"], o["x"][:, [2, 4], :, 2:5], o["bomb"])
    for _k, tr, te in folds(b, o["src"]):
        for j, mask in enumerate(tr):
            assert not np.intersect1d(o["r"][mask], o["r"][te == j]).size
    ref = read("data", bobbin)
    keep = o["lag"] == 32
    for key in ["r", "tick", "u", "v", "core", "age"]:
        np.testing.assert_array_equal(o[key][keep], ref[key])
    np.testing.assert_array_equal(live[keep], ref["live"])
    np.testing.assert_array_equal(kit[keep], ref["kit"])
    np.testing.assert_allclose(path[keep, -1], ref["path"][:, -1])
    np.savez(store("data"), **o, live=live, kit=kit, gear=gear, path=path, win=d.win.to_numpy()[o["r"]])


if __name__ == "__main__":
    main()
