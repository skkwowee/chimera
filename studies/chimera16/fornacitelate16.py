"""Fornacite. Forecast the first incoming firearm injury after a
quarter second and by one second. Earlier injury remains a negative,
as do death or round end without injury. Fit a separate direct head
and integrate the two conditional heads using predicted survival.
"""

import time

import numpy as np
from carminitenet16 import ROOT, development, fit, g, prepare, tensor, torch, truth
from carminitescore16 import OLD, forecasts, risk

FILE = ROOT / "fornacitelate-lead-local.npz"

from fornacitefocus16 import design


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = design(inputs, z)
    live = tensor(z["live"].astype("f"))
    a = truth(z)
    a[:, :, :3] *= 1 - a[:, :, 4:5]
    y = tensor(a)
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(OLD) as f:
        for key in save:
            np.testing.assert_array_equal(f[key], z[key])
        death = {split: risk(f, split, z) for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"])}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "full", "wrong", "delay"):
            x = make(name)
            p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132)], 0)
            assert np.isfinite(p).all()
            if name == "full":
                save[split + "_direct"] = p[:, :, 0].astype("f2")
            save[split + "_" + name] = forecasts(p, death[split])[:, :, 0].astype("f2")
            print(split, name, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
