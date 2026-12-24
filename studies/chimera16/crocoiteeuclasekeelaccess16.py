"""Clock, as-of kit and defuse progress at Loom kills. Keep later events in separate targets."""

import numpy as np
from crocoiteeuclaseloommodel16 import data, read
from crocoiteeuclaseloommodel16 import store as loom
from crocoiteeuclaseorbitgear16 import gear
from crocoiteeuclasespurdata16 import geometry, resources
from crocoiteeuclasevanesector16 import OUT
from fuseclock16 import rounds


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    i, dt = z["i"], z["dt"]
    r = n["r"][i]
    tick = n["tick"][i] + dt
    age = n["age"][i] + dt
    elapsed = n["elapsed"][i] + dt
    live = z["x"][:, -1, :, 0] > 0
    kit, equipment = resources(d, dict(r=r, tick=tick, age=age, elapsed=elapsed), live)
    alt, _ = gear(d, dict(r=r, t=tick, start=tick - elapsed, live=live))
    print("kit mismatch", np.count_nonzero(alt != kit[:, 5:]))
    line, path, _ = geometry(d, r, z["x"][:, [0, -1], :, 2:5], n["bomb"][i])
    active = np.zeros_like(live)
    progress = np.zeros_like(live, dtype=int)
    prior = np.zeros(len(i), bool)
    touch = np.full(live.shape, 9999)
    alive = np.zeros_like(live)
    end = np.zeros(len(i), int)
    for rnd, start, _bomb, x, _c in rounds(d):
        for k in np.flatnonzero(r == rnd):
            t = tick[k] - start
            assert t == age[k]
            np.testing.assert_array_equal(x[t], z["x"][k, -1])
            doing = (x[:, :, 1] > 0) & (x[:, :, 0] > 0)
            active[k] = doing[t]
            prior[k] = doing[: t + 1, 5:].any()
            for v in np.flatnonzero(active[k]):
                past = np.where(~doing[:t, v])[0]
                progress[k, v] = t - past[-1] - 1
            for v in range(5, 10):
                future = np.flatnonzero(doing[t + 1 :, v])
                if len(future):
                    touch[k, v] = 1 + future[0]
            end[k] = len(x) - 1 - t
            alive[k] = x[min(t + 128, len(x) - 1), :, 0] > 0
    print(
        "active", active.sum(), "progress", progress.max(), "ended", sum(end < 128), "touch", sum(touch.min(1) <= 128)
    )
    assert progress.max() <= 128
    np.savez(
        store("access"),
        r=r,
        i=i,
        tick=tick,
        age=age,
        live=live,
        kit=kit,
        equipment=equipment,
        line=line,
        path=path,
        active=active,
        prior=prior,
        progress=progress,
        touch=touch,
        end=end,
        alive=alive,
    )


if __name__ == "__main__":
    main()
