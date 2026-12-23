"""Separate risk of any death, victim side, and identity within that side."""

import numpy as np
import pandas as pd
from crocoiteeuclasereednet16 import rotate
from crocoiteeuclasereedscore16 import (
    CLOCKS,
    NAMES,
    OUT,
    SPLITS,
    TAIL,
    baseline,
    costs,
    file,
    integrate,
    load,
    losses,
    matched,
    old,
    path,
    score,
    shift,
    spread,
    table,
    units,
    update,
)


def factor(p):
    by = p.reshape(len(p), 2, 5)
    mass = by.sum(2, keepdims=True)
    total = mass.sum(1, keepdims=True)
    return total, mass / total.clip(1e-15), by / mass.clip(1e-15)


def variants(p, q, live):
    u, s, i = factor(p)
    v, t, j = factor(q)

    def join(total, side, within):
        return (total * side * within).reshape(len(p), 10)

    np.testing.assert_allclose(join(v, t, j), q, atol=1e-9)
    yield "prior", p
    yield "all", q
    yield "side", join(u, t, i)
    yield "within", join(u, s, j)
    yield "who", join(u, t, j)
    yield "when", join(v, s, i)
    yield "fixedwithin", join(v, t, i)
    yield "fixedside", join(v, s, j)
    rot = rotate(live)
    swap = (j - i).reshape(len(p), 10)[np.arange(len(p))[:, None], rot].reshape(j.shape)
    z = (i + swap).clip(0, 1)
    yield "wrongwithin", join(u, t, z / z.sum(2, keepdims=True).clip(1e-15))
    yield "wrongside", join(u, (2 * s - t).clip(0, 1), i)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(file("net")) as f,
        np.load(file("direct")) as direct,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
    ):
        for split in SPLITS:
            for h in CLOCKS:
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                initial, prior = baseline(g[split] * 1.025, h)
                pred = update(f, split, h, prior)
                k = split + "_" + str(h) + "_"
                orig = integrate(t, initial)
                mist = tail[split + "_finish"]
                values = {}
                for tag, p in variants(prior, pred["new"], a["live"]):
                    assert (p.sum(1) <= 1 + 1e-8).all() and not p[~a["live"]].any()
                    v = shift(mist, integrate(t, p), orig, 1)
                    health = shift(v, direct[k + "health"], direct[k + "old"], 0.5)
                    values[tag] = np.c_[costs(a, p), losses(b["win"], v), losses(b["win"], health)]
                groups = units(dict(r=ids), r, dict(all=keep))
                for target in ("prior", "side", "all"):
                    score(
                        rows,
                        d,
                        groups,
                        split,
                        "tick" + str(h),
                        values,
                        NAMES + ["win", "winlog", "health", "healthlog"],
                        target,
                    )
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedside.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
