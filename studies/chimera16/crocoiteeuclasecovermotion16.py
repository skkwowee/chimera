"""Estimate conditional movement among survivors, then multiply by survival.
Anchors are fixed before fitting any branch."""

import numpy as np
from crocoiteeuclasecoversite16 import FILE as SITE
from crocoiteeuclasecoversite16 import ROOT, development, fit, g, inputs, sample, site, torch

FILE = ROOT / "crocoiteeuclasecovermotion-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = inputs(z)
    y, route = site(z, a)
    i = a["s"][a["q"]]
    now = a["current"][:, 0]
    proj = a["project"][:, 0]
    anchor = (now + proj) / 2
    with np.load(SITE) as b:
        np.testing.assert_array_equal(b["y"], y)
    alive = y[:, 9] == 0
    # A death from a non-gun source also sets access to zero.
    from crocoiteeuclasecoverroute16 import FILE as ROUTE

    with np.load(ROUTE) as f:
        survive = f["hp"][f["k"], 4, f["u"]] > 0
    assert np.all(alive[survive])
    target = y[:, 8]
    xx = {k: np.c_[make("full"), route(k)] for k in ("full", "still", "linear")}
    labels = np.c_[0.5 + 0.5 * (target - anchor), 0.5 + 0.5 * (target - now), target, y[:, :8]].astype("f")
    assert labels.min() >= 0 and labels.max() <= 1
    out = {k: a[k] for k in ("s", "q", "j", "u", "current", "project", "pick")}
    out.update(survive=survive, target=target)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"])]:
            yy = labels.copy()
            if mode == "direct":
                yy[:, 3:] = 0
            p = fit(x, yy, tr[:, i] & survive, te[:, i], 1031, True).sum(0)
            out[split + "_" + mode] = np.c_[anchor + 2 * p[:, 0] - 1, now + 2 * p[:, 1] - 1, p[:, 2]].clip(0, 1)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
