"""Stolzite. Forecast current carrier death within two seconds without
a recorded plant completion in that interval. A proxy for jeopardy,
not evidence of a plant attempt. Predict ten-second plant and T win
at the same clocks. Restrict both fitting and scoring to held bombs.
"""

import numpy as np
from wulfeniteclock16 import features
from wulfenitecover16 import extra, inventory
from wulfenitejoint16 import REF, ROOT, development, fit, g, labels, load, prepare, targets, tensor, time, torch

FILE = ROOT / "stolzitenet-danger-local.npz"


def outcomes(z, w, d):
    lag = labels(z, w, d)
    c4, _ = inventory(z, w)
    keep = (lag > 0) & c4.any(1)
    dead = targets(z)[-1]
    loss = (dead * c4).sum(1) > 0
    y = np.c_[loss & (lag > 128), lag <= 640, z["win"] == (z["u"] < 5)]
    return keep, y[keep].astype("f"), dead


def arms(z, w, inputs):
    added = extra(z, w, inputs)
    current = features(z, w, inputs)

    def make(name):
        fight = added(name if name in ("base", "local", "fight", "wrong") else "guard")
        state = current("full")[:, -9:]
        if name in ("base", "guard"):
            state = state * 0
        return torch.cat([fight, state], 1)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    w = load(z)
    keep, truth, dead = outcomes(z, w, d)
    make = arms(z, w, inputs)
    actual = tensor((6 * dead[:, :5].sum(1) + dead[:, 5:].sum(1))[keep])
    y = tensor(truth)
    print(len(truth), truth.mean(0))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(REF) as f:
        for k in save:
            np.testing.assert_array_equal(z[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = f[split + "_none"][keep]
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            mass = tensor(p)
            for name in ("base", "guard", "local", "fight", "full", "wrong", "direct"):
                if split != "strict" and name not in ("guard", "local", "full", "wrong", "direct"):
                    continue
                x = make(name)[tensor(keep)]
                mode = "direct" if name == "direct" else "joint"
                v = np.mean(
                    [fit(x, y, tr[:, keep], te[:, keep], seed, actual, mass, mode) for seed in (811, 812, 813)], 0
                )
                assert np.isfinite(v).all()
                save[split + "_" + name] = v
                print(
                    split,
                    name,
                    round(time.monotonic() - start, 2),
                    ((v[:, :3] - y.cpu().numpy()) ** 2).mean(0),
                    flush=True,
                )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
