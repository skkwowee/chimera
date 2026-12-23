"""Project the last-tick identity distribution to a common count forecast."""

import numpy as np
from crocoiteeuclaseazuritejoint16 import FILE as ANCHOR
from crocoiteeuclasemicanet16 import BITS, GROUP, OUT, SPLITS, compile_process, predict
from crocoiteeuclaseonyxedgeprice16 import compile_process as tagged
from crocoiteeuclaseonyxedgeprice16 import forecasts, graph, load, partition
from crocoiteeuclasezincitefinal16 import FILE as NET

FILE = OUT / "crocoiteeuclaseagatemask-local.npz"


def main():
    b, z, d, _ = load()
    export = compile_process(rosters=True)
    call = tagged()
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    parts = graph(b)[-3:]
    # Enumerate all feasible side-specific subsets including zero.
    n, m = np.where((roster[:, None] & np.arange(1024)) == np.arange(1024))
    key = n * 36 + GROUP[m]
    denom = np.bincount(key, minlength=len(roster) * 36)[key]
    out = dict(n=n, m=m)
    with np.load(NET) as a, np.load(ANCHOR) as old:
        for split in SPLITS:
            x, h = partition(old, split + "_pad", call, roster, parts)
            v, _ = next(pair for method, pair in forecasts(x, h) if method == "mix")
            target = v[:, :36]
            for mode in ("instant", "forward", "pad"):
                src = old if mode == "pad" else a
                name = split + "_" + mode
                dist = np.zeros((len(roster), 1024))

                def collect(*args, dist=dist):
                    return export(*args, dist)

                p = predict(collect, src[name + "_rate"], b["alive"], b["killer"])
                np.testing.assert_allclose(dist @ BITS, p[:, :10], atol=1e-10)
                pm = dist @ np.eye(36)[GROUP]
                p0 = pm[n, GROUP[m]]
                prob = target[n, GROUP[m]] * np.divide(dist[n, m], p0, out=1.0 / denom, where=p0 > 0)
                np.testing.assert_allclose(
                    np.bincount(key, weights=prob, minlength=len(target) * 36).reshape(-1, 36), target, atol=1e-8
                )
                out[name] = prob
            out[split + "_uniform"] = target[n, GROUP[m]] / denom
            print(split, len(n), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
