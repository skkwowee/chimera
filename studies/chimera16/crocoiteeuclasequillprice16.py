"""Integrate the same fold-specific round prices under each casualty forecast."""

import numpy as np
import pandas as pd
from crocoiteeuclaselarchprice16 import prices, spread
from crocoiteeuclaseopalinerace16 import GALE, TAIL, losses, shift
from crocoiteeuclasequillfusion16 import CLOCKS, OUT, SPLITS, load, models, old, path, score, units


def table(b, a, split, site):
    b = dict(b)
    b[split + "_tr"] = b[split + "_tr"] & a["ok"]
    n = len(a["ok"])
    j = np.arange(10)
    ct = np.broadcast_to(j >= 5, (n, 10))
    back = a["killer"][:, None] == j
    feat = np.stack([ct, ~ct, back & ct, back & ~ct], 2).astype(float)
    obs = (feat * a["y"][:, :, None]).sum(1)
    return prices(b, split, site, obs, np.concatenate([feat, np.zeros((n, 1, 4))], axis=1))


def integrate(t, p):
    return t[:, 10] + ((t[:, :10] - t[:, 10:]) * p).sum(1)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(path("net")) as net, np.load(old("gradient")) as g, np.load(TAIL) as tail, np.load(GALE) as gale:
        for split in SPLITS:
            k = split + "_"
            t = table(b, a, split, site)
            anchor = tail[k + "finish"]
            for h in CLOCKS[1:]:
                keep = a[str(h) + "_valid"] & a["ok"]
                pred = models(net, g[split] * 1.025, k, h)
                key = "base" if h == 32 else "cue"
                raw = {
                    name: integrate(t, pred[name])
                    for name in ["initial", "prior", key + "_half", key + "_full", key + "_mix", "base"]
                }
                predwin = dict(
                    mist=anchor, direct=gale[k + "spread_direct"], process=raw["initial"], fresh=raw[key + "_half"]
                )
                for name, v in raw.items():
                    if name != "initial":
                        predwin[name] = shift(anchor, v, raw["initial"], 1)
                groups = units(dict(r=ids), r, dict(all=keep))
                values = {name: losses(b["win"], v) for name, v in predwin.items()}
                for name in ("mist", "prior"):
                    score(rows, d, groups, split, "tick" + str(h), values, ["brier", "log"], name)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequillprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
