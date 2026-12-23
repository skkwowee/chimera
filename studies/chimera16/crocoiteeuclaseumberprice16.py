"""Transfer only the change unexplained by initial conditions to an existing forecast."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import (
    TAIL,
    baseline,
    file,
    integrate,
    losses,
    matched,
    old,
    score,
    shift,
    spread,
    table,
    units,
)
from crocoiteeuclasereedside16 import variants
from crocoiteeuclasesabletest16 import forecast, local
from crocoiteeuclaseumbernet16 import OUT, SPLITS, dest, load, path
from scipy.special import expit, logit


def tilt(p, x, scale=0.5):
    u = p * np.exp((x * scale).clip(-10, 10))
    return u / (1 - p.sum(1, keepdims=True) + u.sum(1, keepdims=True))


def add(p, x, w=0.5):
    return expit(logit(p.clip(0.00001, 0.99999)) + w * x)


def refs(b, a, split, h, rate, anchor, hp, f, site):
    tmp, keep = matched(b, a, split, h)
    initial, prior = baseline(rate, h)
    t = table(tmp, a, split, site)
    base = shift(anchor, integrate(t, prior), integrate(t, initial), 1)
    health = shift(base, hp[f"{split}_{h}_health"], hp[f"{split}_{h}_old"], 0.5)
    p = forecast(f, split, h, prior, ("dosemotion",))["dosemotion"]
    side = dict(variants(prior, p, a["live"]))["side"]
    chosen = shift(health, integrate(t, side), integrate(t, prior), 1)
    return keep, prior, t, base, health, p, chosen


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(dest("shock")) as shock,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                keep, _, _, base, health, _, chosen = refs(
                    b, a, split, h, g[split] * 1.025, tail[split + "_finish"], hp, f, site
                )
                vals = dict(prior=base, health=health, reference=chosen)
                groups = units(dict(r=ids), r, dict(all=keep))
                for mode in ("raw", "basic", "expected"):
                    for part in ("full", "ridge", "hp", "pose", "aim", "turn", "body"):
                        key = mode + "_" + part
                        x = shock[k + key]
                        vals[key] = add(base, x)
                        if part in ("full", "ridge", "hp"):
                            vals[key + "_one"] = add(base, x, 1)
                        if part in ("pose", "body", "aim", "turn"):
                            vals[key + "_health"] = add(health, x)
                    vals[mode + "_split"] = add(add(base, shock[k + mode + "_hp"], 1), shock[k + mode + "_pose"])
                values = {j: losses(b["win"], v) for j, v in vals.items()}
                for ref in ("reference", "expected_full"):
                    score(rows, d, groups, split, "tick" + str(h), values, ["win", "log"], ref)
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumberprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
