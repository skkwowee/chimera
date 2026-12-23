"""Probe the flash_duration field using fixed endpoint coefficients."""

import numpy as np
import pandas as pd
from crocoiteeuclasereednet16 import batches, file
from crocoiteeuclasereedscore16 import (
    CLOCKS,
    NAMES,
    OUT,
    SPLITS,
    adjust,
    baseline,
    costs,
    load,
    old,
    path,
    score,
    units,
)
from crocoiteeuclasereedturn16 import angles, overlay


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    live = a["live"]
    with np.load(path("net")) as net, np.load(file("fit")) as f, np.load(old("gradient")) as g:
        for h in CLOCKS:
            j = str(h) + "_"
            end = np.searchsorted(z["off"], h)
            x = z["x"][s, end]
            start = z["x"][s, 4, :, 14]
            duration = x[:, :, 14]
            active = duration > 0
            keep = a[j + "valid"] & a["ok"]
            sel = keep[:, None] & active & live
            same = (duration == start) & sel
            print(h, sel.sum(), same.sum(), (keep & same.any(1)).sum())
            view = z["view"][s, end - 1]
            aim = angles(x, x[:, :, 3:5]) * view
            states = {}
            for name, gate in dict(
                base=active,
                off=np.zeros_like(active),
                rise=duration > start,
                strong=duration > 2,
                recent=(duration > start) & (duration > 1),
                flag=active,
            ).items():
                v = overlay(x, aim * (~gate[:, :, None] if name != "flag" else 1), live, a[j + "base"])
                v[:, :, 6] = gate * live
                states[name] = v
            for split in SPLITS:
                k = split + "_" + j
                beta = net[k + "base_beta"]
                _, prior = baseline(g[split] * 1.025, h)
                values = {}
                for tag, v in states.items():
                    p = np.zeros_like(prior)
                    ix = 0
                    for _, te in batches(b, split):
                        i, u = np.where(te)
                        w = beta[ix + i, :, 0]
                        ix += len(te)
                        odds = np.exp((v[u] * w[:, None, :]).sum(2)) * live[u]
                        p[u] = odds / (1 + odds.sum(1, keepdims=True))
                    if tag == "base":
                        np.testing.assert_allclose(p[keep], f[k + "now"][keep], atol=1e-6)
                    values[tag] = costs(a, adjust(prior, p, f[k + "old"], 0.5))
                groups = units(dict(r=ids), r, dict(all=keep, unchanged=keep & same.any(1)))
                score(rows, d, groups, split, "tick" + str(h), values, NAMES, "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedflash.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
