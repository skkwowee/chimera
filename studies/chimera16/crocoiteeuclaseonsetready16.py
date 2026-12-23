"""Check the readiness proxy against subsequent demo firearm emissions.
Report observational hazards on living actors, stratified by immediate threat."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoiteeuclaseonsetgun16 import KIT, state
from crocoiteeuclaseonsetinput16 import GRID, keys, sample


def labels(a, b):
    z = sample()
    t, u = a["t"], a["u"]
    q = a["s"][a["q"]]
    tick = b["tick"][t]
    np.testing.assert_array_equal(tick, z["t"][q] + 32 * (a["j"] + 1))
    stamp = (100 * z["r"][q].astype(np.int64) + u) * 10**7 + tick
    log = keys()["fire"]
    lag = np.r_[log, 10**18][np.searchsorted(log, stamp, "right")] - stamp
    arr = state(b, 1)
    x, role, loaded, wait, delay, recoil, penalty, shots, age, speed = [v[t, u] for v in arr]
    view = a["x"][:, :, 18].any(1)
    seen = a["x"][:, :, 59].any(1)
    changed = b["guns"][t, 0, u] != b["guns"][t, 1, u]
    return dict(
        lag=lag, role=role, loaded=loaded, wait=wait, recoil=recoil, speed=speed, view=view, seen=seen, changed=changed
    )


def strata(v):
    wait = v["wait"]
    loaded = v["loaded"]
    return dict(
        all=wait >= 0,
        ready=loaded & (wait <= 0),
        soon=loaded & (wait > 0) & (wait <= 8),
        later=loaded & (wait > 8) & (wait <= 16),
        long=loaded & (wait > 16),
        unloaded=~loaded,
        scoped=v["role"] == 4,
        rifle=v["role"] == 5,
        utility=v["role"] == 2,
        changed=v["changed"],
        spray=v["recoil"] > 0.25,
        slowed=v["speed"] < 0.95,
    )


def main():
    rows = []
    with np.load(GRID) as a, np.load(KIT) as b:
        v = labels(a, b)
        lag = v["lag"]
        y = a["y"]
        for name, m in strata(v).items():
            for scope, k in dict(all=lag >= 0, view=v["view"], seen=v["seen"], mutual=v["view"] & v["seen"]).items():
                h = m & k
                if not h.any():
                    continue
                rows.append(
                    dict(
                        group=name,
                        scope=scope,
                        n=h.sum(),
                        rounds=len(np.unique(a["q"][h])),
                        fire8=(lag[h] <= 8).mean(),
                        fire16=(lag[h] <= 16).mean(),
                        fire32=(lag[h] <= 32).mean(),
                        fire64=(lag[h] <= 64).mean(),
                        before_timer=(lag[h] < v["wait"][h] - 1).mean(),
                        kill=y[h, 0].mean(),
                        death=y[h, 1].mean(),
                        loss=y[h, 2].mean(),
                        trade=y[h, 6].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseonsetready.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
