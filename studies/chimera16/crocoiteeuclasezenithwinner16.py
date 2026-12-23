"""Add a fixed directional correction for clear aim to two winner forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemdata16 import G
from crocoiteeuclasexylemscore16 import (
    OUT,
    SPLITS,
    TAIL,
    anchor,
    file,
    integrate,
    load,
    local,
    losses,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    unit,
    units,
    variants,
    wake,
)
from crocoiteeuclaseyarrowprice16 import expected
from crocoiteeuclaseyarrowtime16 import estimates, prev
from crocoiteeuclaseyarrowtime16 import store as last
from crocoiteeuclasezenithnet16 import prior, store
from scipy.special import expit, logit


def normalized(q):
    return q / (0.25 + q.sum(1, keepdims=True))


def marks(f, g, ray, split):
    level = f["observed_line"]
    yield "line", level
    yield "change", level - f[split + "_move_line"]
    yield "free", f["observed_free"]
    yield "trade", f["observed_reply"]
    for tag in ("now", "lag", "wrong", "forward"):
        k = ray["32_" + tag]
        yield tag, normalized(k[:, :, 3])
    current = ray["32_now"]
    yield "body", normalized(current[:, :, 1] + current[:, :, 2])
    yield "blend", 0.5 * (level + normalized(current[:, :, 3]))
    yield "shoot", normalized(level * g["32_cue"][:, :, 4])


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(last("net")) as net,
        np.load(last("value")) as value,
        np.load(prev("race")) as race,
        np.load(prev("pair")) as pair,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
        np.load(store("contact")) as contact,
        np.load(prior("data")) as data,
        np.load(store("ray")) as ray,
    ):
        for split in SPLITS:
            keep, risk, t, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            groups = units(dict(r=ids), r, dict(all=keep))
            p, q = anchor(risk, duel, split)
            win = shift(health, integrate(t, dict(variants(risk, q, a["live"]))["side"]), integrate(t, risk), 1)
            chance, who, _ = estimates(split, p, pair, race, net)
            earlier = race[split + "_0_cue"]
            stale = (unit(earlier) + pair[split + "_0_help"]) / 2
            before = 0.3 * risk.sum(1, keepdims=True) + 0.7 * earlier.sum(1, keepdims=True)
            tab = value[split + "_full"]
            start = expected(tab, stale * before)
            end = expected(tab, who * chance)
            blend = (win + shift(health, end, start, 2)) / 2
            for panel, ref in dict(wake=win, yarrow=blend).items():
                vals = dict(base=losses(b["win"], ref))
                for name, x in marks(contact, data, ray, split):
                    delta = x @ np.where(G < 5, 1.0, -1.0)
                    for w in (0.125, 0.25, 0.5):
                        v = expit(logit(ref.clip(1e-7, 1 - 1e-7)) + delta * w)
                        vals[name + str(w)] = losses(b["win"], v)
                score(rows, d, groups, split, panel, vals, ["win", "log"], "base")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezenithwinner.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
