"""Reunite the ordered early/late forecasts for first casualties and winner prices."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import TAIL, integrate, losses, shift, spread, table, update
from crocoiteeuclasereedside16 import variants
from crocoiteeuclasesablescore16 import (
    CLOCKS,
    NAMES,
    OUT,
    SPLITS,
    adjust,
    baseline,
    costs,
    file,
    load,
    local,
    matched,
    next_death,
    old,
    path,
    score,
    units,
)


def race(f, rate, split, h, margin):
    _, prior = baseline(rate, h)
    end = h + margin - 1
    exposure = (np.clip(end - 32 * np.arange(4), 0, 32) - np.clip(h - 32 * np.arange(4), 0, 32)) / 32
    early = next_death(rate * exposure, np.full(len(rate), 128))
    late = (prior - early).clip(0, 1) / (1 - early.sum(1, keepdims=True)).clip(1e-10)
    k = f"{split}_{h}_{margin}_"

    def refresh(p, stage, tag="sequence", w=0.5):
        return adjust(p, f[k + stage + "_" + tag], f[k + stage + "_old"], w)

    front = refresh(early, "early")
    back = refresh(late, "late")

    def join(e, l):
        return e + (1 - e.sum(1, keepdims=True)) * l

    np.testing.assert_allclose(join(early, late), prior, atol=1e-8)
    return dict(
        both=join(front, back),
        front=join(front, late),
        back=join(early, back),
        state=join(refresh(early, "early", "now"), refresh(late, "late", "now")),
        soft=join(front, refresh(late, "late", w=0.25)),
        strong=join(refresh(early, "early", w=0.75), back),
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(local("net")) as f, np.load(file("net")) as reed, np.load(old("gradient")) as g, np.load(TAIL) as tail:
        for split in SPLITS:
            for h in CLOCKS:
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                rate = g[split] * 1.025
                initial, prior = baseline(rate, h)
                ref = integrate(t, initial)
                anchor = tail[split + "_finish"]
                previous = update(reed, split, h, prior)["new"]
                pred = dict(prior=prior, reed=previous)
                for m in (16, 32):
                    p = race(f, rate, split, h, m)
                    pred.update({key + str(m): v for key, v in p.items()})
                    pred["side" + str(m)] = dict(variants(prior, p["both"], a["live"]))["side"]
                pred["average"] = (pred["both16"] + pred["both32"]) / 2
                groups = units(dict(r=ids), r, dict(all=keep))
                values = {}
                for key, p in pred.items():
                    v = shift(anchor, integrate(t, p), ref, 1)
                    values[key] = np.c_[costs(a, p), losses(b["win"], v)]
                for tag in ("reed", "both32"):
                    score(rows, d, groups, split, "tick" + str(h), values, NAMES + ["win", "winlog"], tag)
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesablerace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
