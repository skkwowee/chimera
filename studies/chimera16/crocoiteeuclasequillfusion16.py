"""Condition the earlier process on survival and apply a relative-risk update."""

import numpy as np
import pandas as pd
from crocoiteeuclasequillscore16 import (
    CLOCKS,
    NAMES,
    OUT,
    SPLITS,
    complete,
    costs,
    load,
    next_death,
    old,
    path,
    score,
    units,
)


def adjust(prior, p, q, weight):
    rate = complete(prior) * (complete(p).clip(1e-6) / complete(q).clip(1e-6)) ** weight
    return (rate / rate.sum(1, keepdims=True))[:, :10]


def models(net, rate, k, h):
    j = k + str(h) + "_"
    full = np.full(len(rate), 128)
    initial = next_death(rate, full)
    later = rate.copy()
    later[..., 0] *= 1 - h / 32
    prior = next_death(later, full)
    pred = dict(initial=initial, prior=prior, base=net[j + "base"])
    for name in ("base", "cue") if h != 32 else ("base",):
        p = net[j + name]
        q = net[k + "0_" + name]
        pred[name + "_half"] = adjust(initial, p, q, 0.5)
        pred[name + "_full"] = adjust(initial, p, q, 1)
        pred[name + "_mix"] = (prior + p) / 2
    if h == 16:
        for name in ("wrong", "prior", "move", "help", "change"):
            pred["test_" + name] = adjust(
                initial, net[j + name], net[k + "0_" + ("cue" if name == "change" else name)], 0.5
            )
    return pred


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(path("net")) as net, np.load(old("gradient")) as g, np.load(path("student")) as st:
        for split in SPLITS:
            k = split + "_"
            rate = g[split] * 1.025
            values = {name[len(k) :]: costs(a, st[name]) for name in st.files if name.startswith(k)}
            values.update(base=costs(a, net[k + "0_base"]), initial=costs(a, next_death(rate, np.full(len(r), 128))))
            score(rows, d, units(dict(r=ids), r, dict(all=a["ok"])), split, "student", values, NAMES, "base")
            for h in CLOCKS[1:]:
                keep = a[str(h) + "_valid"] & a["ok"]
                pred = models(net, rate, k, h)
                groups = units(dict(r=ids), r, dict(all=keep))
                values = {name: costs(a, v) for name, v in pred.items()}
                for name in ("prior", "cue_half" if h != 32 else "base_half"):
                    score(rows, d, groups, split, "tick" + str(h), values, NAMES, name)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequillfusion.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
