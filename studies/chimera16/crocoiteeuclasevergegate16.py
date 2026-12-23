"""Gate side-price revisions by prior casualty probability or observed activity."""

import numpy as np
from crocoiteeuclaseumberprice16 import (
    SPLITS,
    TAIL,
    file,
    integrate,
    load,
    local,
    old,
    path,
    refs,
    shift,
    spread,
    variants,
)
from crocoiteeuclasevergenet16 import store


def side_price(prior, ratio, exponent, a, t, health):
    new = prior * ratio**exponent
    side = dict(variants(prior, new, a["live"]))["side"]
    return shift(health, integrate(t, side), integrate(t, prior), 1)


def models(a, f, k, h, prior, t, base, health, chosen):
    mass = prior.sum(1, keepdims=True)
    shot = a[str(h) + "_shot"].any(1)[:, None]
    damage = a[str(h) + "_damage"].any(1)[:, None]
    sight = (a[str(h) + "_base"][:, :, 14].max(1) > 0.15)[:, None]
    ratio = f[k + str(h) + "_dosemotion"] / f[k + "0_dosemotion"].clip(1e-12)
    variants0 = dict(
        half=0.5,
        full=1.0,
        large=1.5,
        linear=0.5 + mass,
        inverse=1.5 - mass,
        hard=np.where(mass < 0.25, 0.5, 1.0),
        opposite=np.where(mass < 0.25, 1.0, 0.5),
        spread=0.5 + 2 * mass * (1 - mass),
        extreme=1.5 - 2 * mass * (1 - mass),
        fired=np.where(shot, 1.5, 1.0),
        hurt=np.where(damage, 1.5, 1.0),
        aligned=np.where(sight, 1.5, 1.0),
        stable=np.where(sight, 1.0, 1.5),
        quiet=np.where(shot, 1.0, 1.5),
    )
    values = {name: side_price(prior, ratio, w, a, t, health) for name, w in variants0.items()}
    keep = a["ok"] & a[str(h) + "_valid"]
    np.testing.assert_allclose(values["half"][keep], chosen[keep], atol=1e-7)
    values.update(base=base, hp=health)
    return values


def main():
    b, _, _, _ = load()
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    out = {}
    with (
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                keep, prior, t, base, health, _, chosen = refs(
                    b, a, split, h, g[split] * 1.025, tail[split + "_finish"], hp, f, site
                )
                pred = models(a, f, k, h, prior, t, base, health, chosen)
                pred.update(mass=prior.sum(1), keep=keep, mist=tail[split + "_finish"])
                for j, v in pred.items():
                    out[k + j] = v
                print(k)
    np.savez(store("gate"), **out)


if __name__ == "__main__":
    main()
