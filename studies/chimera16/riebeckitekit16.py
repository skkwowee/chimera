"""Riebeckite. Exact active items and gun timers for every player.

Use only the development Hausmannite clocks and the 16 ticks
before each. Join round start for stable roster ordering. Assert
clock, living health and ammo against the separate pose source.
No future poses or labels. A second extraction verifies equality.
Active weapon fields and cooldowns are observational proxies.
Keep all extracted records local in BRAUNITE_CACHE.
"""

import time

import numpy as np
import pandas as pd
from ferberiteduel16 import CACHE, OUT, development, read
from zoisitekit16 import read_demo, sources

FILE = CACHE / "riebeckitekit-prefix-local.npz"


def build():
    begin = time.monotonic()
    z = read()
    fr = development()[0].iloc[z["r"]]
    groups = fr.groupby(fr.series.astype(str) + "/" + fr.demo).indices
    paths = {k: p for p, k in sources() if k in groups}
    print("demos", len(paths), len(groups), flush=True)
    assert len(paths) == len(groups)
    tick = z["tick"]
    x = np.zeros((len(tick), 2, 10, 13), "f")
    item = np.empty((len(tick), 2, 10), "U48")
    for number, (key, idx) in enumerate(groups.items(), 1):
        with np.load(OUT / "smokecenters_local" / (key.replace("/", "_") + ".npz")) as f:
            start = f["rounds"][fr["round"].to_numpy()[idx] - 1, 0]
        np.testing.assert_array_equal(tick[idx] - start, np.rint(z["compact"][idx, 1] * 90 * 64).astype(int))
        x[idx], item[idx] = read_demo(paths[key], start, tick[idx])
        live = z["state"][idx, :, 5] > 0
        for i, j in ((10, 5), (8, 8)):
            np.testing.assert_array_equal(np.nan_to_num(x[idx, 1, :, i])[live], z["state"][idx, :, j][live])
        if number % 5 == 1:
            print(number, len(idx), round(time.monotonic() - begin, 2), flush=True)
    code, names = pd.factorize(item.ravel(), sort=True)
    print(len(names), names.tolist(), round(time.monotonic() - begin, 2))
    result = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    result.update(x=x, code=code.reshape(item.shape).astype("i2"), names=np.asarray(names, dtype=str))
    return result


def main():
    result = build()
    if FILE.exists():
        with np.load(FILE) as prior:
            for k, v in result.items():
                np.testing.assert_array_equal(prior[k], v)
    else:
        np.savez(FILE, **result)


if __name__ == "__main__":
    main()
