"""Use predicted future engagement only on the survival branch, no oracle exposures."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemdata16 import G, V, rotate
from crocoiteeuclasezenithnet16 import prior, store
from crocoiteeuclasezephyrscore16 import (
    END,
    OUT,
    SPLITS,
    load,
    loss,
    path,
    score,
    unit,
    units,
)


def quiet(x):
    return 1 - x.sum(1, keepdims=True)


def tilt(p, x):
    risk = p * np.exp(x.clip(-4, 4))
    return risk / (quiet(p) + risk.sum(1, keepdims=True))


def wrong(b, m):
    idx = rotate(b["alive"])
    return m[np.arange(len(m))[:, None], V * 5 + idx[:, G] % 5]


def variants(b, split, f, early):
    a = early[split + "_cue_32"]
    m = early[split + "_cue_64"]
    yield "base", a + quiet(a) * m
    for tag in ("move_line", "help_line", "shuffle_line", "move_free", "move_reply"):
        p = f[split + "_" + tag]
        for w in (1.0, 2.0, 4.0):
            yield tag + str(int(w)), a + quiet(a) * tilt(m, w * p)
    p = f[split + "_move_line"]
    yield "swap", a + quiet(a) * tilt(m, 2 * wrong(b, p))
    yield "carry", a + quiet(a) * tilt(m, 2 * f["carry_line"])
    yield "change", a + quiet(a) * tilt(m, 2 * (p - f["carry_line"]))
    yield "identity", a + quiet(a) * unit(tilt(m, 2 * p)) * m.sum(1, keepdims=True)
    yield "timing", a + quiet(a) * unit(m) * tilt(m, 2 * p).sum(1, keepdims=True)
    yield "average", a + quiet(a) * (m + p) / 2


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"].astype(float)
    keep = a["16_valid"] & a["ok"]
    groups = units(dict(r=ids), r, dict(all=keep))
    survivors = units(dict(r=ids), r, dict(stable=keep & a["32_valid"]))
    with np.load(store("contact")) as f, np.load(prior("early")) as early:
        for split in SPLITS:
            line = f["observed_line"]
            vals = {}
            for name in ("carry", "move", "help", "cue", "shuffle"):
                v = f["carry_line"] if name == "carry" else f[split + "_" + name + "_line"]
                vals[name] = np.c_[
                    ((v - line) ** 2).sum(1) + (quiet(v) - quiet(line)).ravel() ** 2,
                    (quiet(v) - quiet(line)).ravel() ** 2,
                ]
            score(rows, d, survivors, split, "contact", vals, ["distribution", "mass"], "move")
            vals = {k: loss(a, y, m, 64) for k, m in variants(b, split, f, early)}
            score(rows, d, groups, split, "forecast", vals, END, "base")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezenithtransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
