"""Conditional pair choice on event rows and absolute victim and round risk on all rows."""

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
from crocoiteeuclasexylemdata16 import G, V
from crocoiteeuclasexylemnet16 import store, targets, wake


def unit(p):
    return p / p.sum(1, keepdims=True).clip(1e-15)


def marginal(p):
    return p.reshape(-1, 10, 5).sum(2), p @ np.eye(10)[G]


def independent(v, s):
    # Conditional independence within sides, average side probabilities.
    x = v.reshape(-1, 2, 5).sum(2)
    y = s.reshape(-1, 2, 5).sum(2)[:, ::-1]
    return unit(v[:, V] * s[:, G] * ((x + y) / (x * y).clip(1e-15))[:, V // 5])


def marks(pair, net, split):
    prefix = split + "_"
    out = {k[len(prefix) :]: pair[k] for k in pair.files if k.startswith(prefix)}
    for h in (0, 32):
        for tag in ("combo", "base", "crossfire"):
            key = f"{h}_{tag}"
            v, s = [net[prefix + key + "_" + j] for j in ("victim", "shooter")]
            out[key] = independent(v, s)
    return out


def anchor(prior, duel, split):
    args = (prior, duel[split + "_32_combo"], duel[split + "_0_combo"])
    return adjust(*args, 0.75), adjust(*args, 1.5)


def revise(p, q, r, w):
    return unit(p * (q.clip(1e-8) / r.clip(1e-8)) ** w) * p.sum(1, keepdims=True)


def models(prior, duel, split, bank, live):
    v, q = anchor(prior, duel, split)
    yield "wake", v, q
    for tag in ("aim", "help", "cue", "combo"):
        fresh, stale = [marginal(bank[f"{h}_{tag}"])[0] for h in (32, 0)]
        yield "direct_" + tag, fresh * v.sum(1, keepdims=True), fresh * q.sum(1, keepdims=True)
        for power in (0.5, 1, 1.5):
            yield (
                tag + str(power),
                revise(prior, fresh, stale, power) * v.sum(1, keepdims=True) / prior.sum(1, keepdims=True).clip(1e-15),
                revise(prior, fresh, stale, power),
            )
        yield "blend_" + tag, (v + fresh * v.sum(1, keepdims=True)) / 2, (q + fresh * q.sum(1, keepdims=True)) / 2
    target = marginal(bank["32_help"])[0]
    for name in ("within", "side", "wrongwithin", "wrongside"):
        yield name, dict(variants(v, target, live))[name], dict(variants(q, target, live))[name]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"].astype(float)
    victim, gun = marginal(y)
    np.testing.assert_array_equal(gun, targets(b, a)["shooter"])
    with (
        np.load(store("net")) as net,
        np.load(store("pair")) as pair,
        np.load(wake("duel")) as duel,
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
            groups = units(dict(r=ids), r, dict(all=keep))
            event = units(dict(r=ids), r, dict(hit=keep & a["y"].any(1)))
            bank = marks(pair, net, split)
            vals = {}
            for name, m in bank.items():
                v, s = marginal(m)
                np.testing.assert_allclose(m.sum(1), 1)
                vals[name] = np.c_[
                    ((m - y) ** 2).sum(1),
                    -np.log((m * y).sum(1).clip(1e-12)),
                    ((v - victim) ** 2).sum(1),
                    ((s - gun) ** 2).sum(1),
                    (v[:, :5].sum(1) - victim[:, :5].sum(1)) ** 2,
                    (m.argmax(1) == y.argmax(1)).astype(float),
                ]
            score(rows, d, event, split, "choice", vals, ["pair", "log", "victim", "gun", "side", "top"], "32_help")
            vals = {}
            for name, v, q in models(prior, duel, split, bank, a["live"]):
                side = dict(variants(prior, q, a["live"]))["side"]
                win = shift(health, integrate(t, side), ref, 1)
                vals[name] = np.c_[costs(a, v), losses(b["win"], win)]
            score(rows, d, groups, split, "absolute", vals, NAMES + ["win", "winlog"], "wake")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasexylemscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
