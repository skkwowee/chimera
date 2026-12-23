"""Matched fresh-vs-stale updates and comparison against mere passage of time."""

import numpy as np
import pandas as pd
from crocoiteeuclasequillfusion16 import NAMES, adjust, costs, next_death, old, score, units
from crocoiteeuclasequillprice16 import TAIL, integrate, losses, shift, spread, table
from crocoiteeuclasereednet16 import CLOCKS, OUT, SPLITS, file, load, path


def baseline(rate, h):
    time = np.full(len(rate), 128)
    initial = next_death(rate, time)
    later = rate.copy()
    later[..., 0] *= 1 - h / 32
    return initial, next_death(later, time)


def update(f, split, h, prior):
    k = split + "_" + str(h) + "_"
    base = f[k + "old"]
    pred = {tag[len(k) :]: adjust(prior, f[tag], base, 0.5) for tag in f.files if tag.startswith(k)}
    np.testing.assert_allclose(pred["old"], prior, atol=1e-9)
    for tag, v in (("quarter", 0.25), ("three", 0.75), ("full", 1)):
        pred[tag] = adjust(prior, f[k + "new"], base, v)
    new = pred["new"]
    pred["identity"] = new / new.sum(1, keepdims=True).clip(1e-12) * prior.sum(1, keepdims=True)
    pred["clock"] = prior / prior.sum(1, keepdims=True).clip(1e-12) * new.sum(1, keepdims=True)
    pred["raw"] = f[k + "new"]
    pred["mix"] = (prior + pred["raw"]) / 2
    return pred


def matched(b, a, split, h):
    keep = a["ok"] & a[str(h) + "_valid"]
    tmp = dict(b)
    tmp[split + "_tr"] = b[split + "_tr"] & keep
    return tmp, keep


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(file("net")) as f, np.load(old("gradient")) as g, np.load(TAIL) as tail:
        for split in SPLITS:
            k = split + "_"
            for h in CLOCKS:
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                initial, prior = baseline(g[split] * 1.025, h)
                pred = update(f, split, h, prior)
                pred["initial"] = initial
                ref = integrate(t, initial)
                anchor = tail[k + "finish"]
                values = {}
                for j, p in pred.items():
                    v = shift(anchor, integrate(t, p), ref, 1)
                    values[j] = np.c_[costs(a, p), losses(b["win"], v)]
                groups = units(dict(r=ids), r, dict(all=keep))
                for tag in ("new", "old"):
                    score(rows, d, groups, split, "tick" + str(h), values, NAMES + ["win", "winlog"], tag)
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
