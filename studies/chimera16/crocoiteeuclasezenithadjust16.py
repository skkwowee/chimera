"""Evaluate fresh pressure relative to forecast on matched survivors only."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemdata16 import G
from crocoiteeuclasezenithnet16 import prior, store
from crocoiteeuclasezenithtransfer16 import tilt, wrong
from crocoiteeuclasezephyrscore16 import END, OUT, SPLITS, anchor, load, loss, old, path, score, units, wake
from crocoiteeuclasezephyrsequence16 import (
    TAIL,
    file,
    integrate,
    local,
    losses,
    refs,
    shift,
    spread,
    timeline,
    variants,
)
from scipy.special import expit, logit


def signals(b, f, split):
    for tag in ("line", "free", "reply"):
        target = f["observed_" + tag]
        mean = f[split + "_move_" + tag]
        yield "expected_" + tag, target - mean
        yield "level_" + tag, target
        yield "earlier_" + tag, target - f["carry_" + tag]
        yield "rotated_" + tag, target - wrong(b, mean)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"].astype(float)
    groups = units(dict(r=ids), r, dict(all=a["16_valid"] & a["32_valid"] & a["ok"]))
    with (
        np.load(store("contact")) as f,
        np.load(prior("net")) as net,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as fit,
    ):
        for split in SPLITS:
            _, risk, t, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, fit, site
            )
            _, q = anchor(risk, duel, split)
            win = shift(health, integrate(t, dict(variants(risk, q, a["live"]))["side"]), integrate(t, risk), 1)
            m = timeline(net, split, a)["clock"][0]
            vals = dict(base=np.c_[loss(a, y, m, 64), losses(b["win"], win)])
            for name, x in signals(b, f, split):
                signed = x @ np.where(G < 5, 1.0, -1.0)
                for w in (-0.5, 0.5, 1):
                    p = expit(logit(win.clip(0.000001, 0.999999)) + 0.25 * w * signed)
                    vals[name + str(w)] = np.c_[loss(a, y, tilt(m, w * x), 64), losses(b["win"], p)]
            score(rows, d, groups, split, "adjust", vals, END + ["win", "winlog"], "base")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezenithadjust.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
