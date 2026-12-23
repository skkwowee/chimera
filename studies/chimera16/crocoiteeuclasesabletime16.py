"""Allow the price of a death and return to vary by time window."""

import numpy as np
import pandas as pd
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclasesablerace16 import (
    CLOCKS,
    OUT,
    SPLITS,
    TAIL,
    adjust,
    baseline,
    integrate,
    load,
    local,
    losses,
    matched,
    next_death,
    old,
    path,
    score,
    shift,
    spread,
    table,
    units,
)


def stages(f, rate, split, h, m):
    _, prior = baseline(rate, h)
    exposure = (np.clip(h + m - 1 - 32 * np.arange(4), 0, 32) - np.clip(h - 32 * np.arange(4), 0, 32)) / 32
    early = next_death(rate * exposure, np.full(len(rate), 128))
    late = (prior - early).clip(0, 1) / (1 - early.sum(1, keepdims=True)).clip(1e-10)
    k = f"{split}_{h}_{m}_"
    e = adjust(early, f[k + "early_sequence"], f[k + "early_old"], 0.5)
    l = adjust(late, f[k + "late_sequence"], f[k + "late_old"], 0.5)
    return early, prior - early, e, l * (1 - e.sum(1, keepdims=True))


def matrix(tmp, a, split, h, m, site):
    ct = np.broadcast_to(np.arange(10) >= 5, a["y"].shape)
    reply = np.arange(10) == a["killer"][:, None]
    side = np.dstack([ct, ~ct, ct & reply, ~ct & reply]).astype(float)
    cases = np.concatenate(
        [np.dstack([side, side * 0.5]), np.dstack([side, -side * 0.5]), np.zeros((len(ct), 1, 8))], 1
    )
    early = (a["lag"] - h < m)[:, None]
    y = np.c_[a["y"] & early, a["y"] & ~early]
    obs = (cases[:, :20] * y[:, :, None]).sum(1)
    return prices(tmp, split, site, obs, cases)


def value(t, x, y):
    return t[:, 20] + ((t[:, :20] - t[:, 20:]) * np.c_[x, y]).sum(1)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(local("net")) as f, np.load(old("gradient")) as g, np.load(TAIL) as tail:
        for split in SPLITS:
            for h in CLOCKS:
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                rate = g[split] * 1.025
                initial, prior = baseline(rate, h)
                anchor = shift(tail[split + "_finish"], integrate(t, prior), integrate(t, initial), 1)
                groups = units(dict(r=ids), r, dict(all=keep))
                for m in (16, 32):
                    rich = matrix(tmp, a, split, h, m, site)
                    i, j, e, l = stages(f, rate, split, h, m)
                    v = dict(
                        prior=anchor,
                        plain=shift(anchor, integrate(t, e + l), integrate(t, prior), 1),
                        timed=shift(anchor, value(rich, e, l), value(rich, i, j), 1),
                        reverse=shift(anchor, value(rich, l, e), value(rich, j, i), 1),
                    )
                    values = {name: losses(b["win"], p) for name, p in v.items()}
                    score(rows, d, groups, split, f"{h}plus{m}", values, ["win", "log"], "timed")
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesabletime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
