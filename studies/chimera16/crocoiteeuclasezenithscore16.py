"""Evaluate early direct, interval and slot risks together on the full 250 ms risk set."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import adjust
from crocoiteeuclasezenithnet16 import prior, store
from crocoiteeuclasezephyrscore16 import (
    END,
    NAMES,
    OUT,
    SPLITS,
    baseline,
    costs,
    cumulative,
    load,
    loss,
    marginal,
    old,
    path,
    score,
    unit,
    units,
)
from crocoiteeuclasezephyrsequence16 import TAIL, file, integrate, local, losses, refs, shift, spread

H = (32, 64, 96, 128)


def prepare(split, net, early, fit, g):
    full = list(cumulative(early, split, "cue", H))
    raw = net[split + "_cue_128"]
    _, risk = baseline(g[split] * 1.025, 16)
    slots = adjust(risk, fit[split + "_16_16_dosemotion"], fit[split + "_16_0_dosemotion"], 0.5)
    alt = net[split + "_cover_128"]
    return full, raw, slots, alt


def models(split, net, early, fit, g):
    full, raw, s, alt = prepare(split, net, early, fit, g)
    for j, h in enumerate(H):
        q = full[j]
        frac = q / full[-1].clip(1e-14)
        yield (
            h,
            dict(
                interval=q,
                direct=raw * frac,
                cover=alt * frac,
                average=(raw + alt) * 0.5 * frac,
                half=(q + raw * frac) * 0.5,
                help=net[split + "_help_128"] * frac,
                wrong=net[split + "_shuffle_128"] * frac,
                stale=net[split + "_stale_128"] * frac,
                move=net[split + "_move_128"] * frac,
            ),
        )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"].astype(float)
    groups = units(dict(r=ids), r, dict(all=a["16_valid"] & a["ok"]))
    with (
        np.load(store("net")) as net,
        np.load(prior("early")) as early,
        np.load(local("fit")) as fit,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
    ):
        for split in SPLITS:
            for h, bank in models(split, net, early, fit, g):
                vals = {k: loss(a, y, m, h) for k, m in bank.items()}
                score(rows, d, groups, split, "tick" + str(h), vals, END, "direct")
            full, raw, s, alt = prepare(split, net, early, fit, g)
            keep, risk, t, base, health, _, _ = refs(
                b, a, split, 16, g[split] * 1.025, tail[split + "_finish"], hp, fit, site
            )
            ref = integrate(t, risk)
            v, _ = marginal(full[-1])
            m, _ = marginal(raw)
            preds = dict(slot=s, reference=(s + v) / 2, direct=m)
            for name, w in bank.items():
                x, _ = marginal(w)
                preds[name + "_mix"] = (x + s) / 2
                preds[name + "_heavy"] = 0.7 * x + 0.3 * s
                preds[name + "_event"] = unit(x) * (0.7 * x + 0.3 * s).sum(1, keepdims=True)
            vals = {
                k: np.c_[costs(a, p), losses(b["win"], shift(health, integrate(t, p), ref, 1))]
                for k, p in preds.items()
            }
            score(rows, d, groups, split, "full", vals, NAMES + ["win", "winlog"], "reference")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezenithscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
