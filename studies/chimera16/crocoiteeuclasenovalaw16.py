"""Integrate live rosters and trades, also hold Gale's team casualty counts fixed."""

import os

import numpy as np
from crocoiteeuclaseagateprice16 import MASK
from crocoiteeuclasemicanet16 import BITS, GROUP, compile_process, predict
from crocoiteeuclasemicatrade16 import solve
from crocoiteeuclasezincitefinal16 import FILE as PRIOR
from crocoiteeuclasezincitefinal16 import OUT, SPLITS, inputs

MODES = ("base", "full", "geometry", "wrong", "now", "peer", "old", "reverse")


def path(mode):
    return OUT / ("crocoiteeuclasenova" + mode + "-local.npz")


def integrate(call, b, rate, n, mask, law):
    dist = np.zeros((len(rate), 1024))

    def collect(*args):
        return call(*args, dist)

    v = predict(collect, rate, b["alive"], b["killer"])
    np.testing.assert_allclose(dist @ BITS, v[:, :10], atol=1e-9)
    pmf = dist @ np.eye(36)[GROUP]
    seq = solve(rate)
    np.testing.assert_allclose(seq[:, -1, 3], v[:, 33], atol=1e-8)
    target = np.bincount(n * 36 + GROUP[mask], weights=law, minlength=len(rate) * 36).reshape(-1, 36)
    donor = pmf[n, GROUP[mask]]
    ratio = np.divide(target[n, GROUP[mask]], donor, out=np.zeros_like(donor), where=donor > 0)
    dist[n, mask] = np.where(donor > 0, dist[n, mask] * ratio, law)
    np.testing.assert_allclose(dist @ np.eye(36)[GROUP], target, atol=1e-8)
    return dict(raw=v[:, :10], time=v[:, 35:39], pmf=pmf, trade=seq, matched=dist @ BITS)


def main():
    b = inputs()
    call = compile_process(rosters=True)
    mode = os.environ.get("NOVA", "full")
    out = {}
    with np.load(MASK) as g, np.load(path(mode)) as f, np.load(PRIOR) as ref:
        n, mask = g["n"], g["m"]
        for split in SPLITS:
            k = split + "_"
            law = g[k + "instant"]
            rate = f[split]
            if mode == "base":
                np.testing.assert_allclose(rate, ref[k + "instant_rate"], atol=1e-6)
            v = integrate(call, b, rate, n, mask, law)
            out.update({k + j: x for j, x in v.items()})
            print(mode, split)
    np.savez(path("law" + mode), **out)


if __name__ == "__main__":
    main()
