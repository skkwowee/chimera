"""Ablate historical positions, activity sources and sight-line distances."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import NAMES, adjust, costs
from crocoiteeuclaseumberprice16 import (
    OUT,
    SPLITS,
    TAIL,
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
    units,
    variants,
)
from crocoiteeuclasevergecontrol16 import MODES, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("memory")) as g:
        cues = g["32_logged"]
        seen = cues[:, :, :, 1].any((1, 2))
        noisy = (cues[:, :, :, 3:5].any(3) & ~cues[:, :, :, 1:3].any(3)).any((1, 2))
    with (
        np.load(store("control")) as control,
        np.load(store("ray")) as ray,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            keep, prior, t, base, health, p, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            ref = integrate(t, prior)
            groups = units(dict(r=ids), r, dict(all=keep, line=keep & seen, audio=keep & noisy))
            vals = {}
            for name in ("base", "near", "step", *MODES):
                start = f"{split}_0_{name}"
                end = f"{split}_32_{name}"
                if name == "base":
                    oldp = f[f"{split}_32_0_dosemotion"]
                    newp = f[f"{split}_32_32_dosemotion"]
                else:
                    source = control if name in MODES else ray
                    oldp = source[start]
                    newp = source[end]
                v = adjust(prior, newp, oldp, 0.5)
                strong = adjust(prior, newp, oldp, 1)
                if name == "base":
                    np.testing.assert_allclose(v[keep], p[keep], atol=1e-7)
                side = dict(variants(prior, strong, a["live"]))["side"]
                win = shift(health, integrate(t, side), ref, 1)
                vals[name] = np.c_[costs(a, v), losses(b["win"], win)]
            for tag in ("step", "near"):
                score(rows, d, groups, split, "tactical", vals, NAMES + ["win", "winlog"], tag)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevergeablate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
