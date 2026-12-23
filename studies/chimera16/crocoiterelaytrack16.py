"""Separate order, age, and current pose in the trade chain.
Sequence arm appends two nine-column snapshots to current features.
Hold width and initialization fixed across the history controls.
"""

import numpy as np
from crocoiterelaychain16 import ROOT, development, eligible, fit, g, inputs, sample, targets, tensor, torch, world

FILE = ROOT / "crocoiterelaytrack-time-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    use = eligible(z)
    make = inputs(z)
    get = world(z)
    y = tensor(targets(z))
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    base = make("sequence")
    # 33 full inputs, nine each at -1 and +8, six extras and intercept.
    assert base.shape[-1] == 58
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in ("track", "blank", "copy", "early", "middle", "shuffle", "static", "silent", "direct", "flat"):
            if split != "strict" and mode not in ("track", "blank", "copy", "silent", "direct"):
                continue
            x = base.clone()
            if mode == "blank":
                x[:, :, 33:51] = 0
            if mode == "copy":
                x[:, :, 33:42] = base[:, :, 18:27]
                x[:, :, 42:51] = base[:, :, 18:27]
            if mode == "early":
                x[:, :, 42:51] = base[:, :, 33:42]
            if mode == "middle":
                x[:, :, 33:42] = base[:, :, 42:51]
            if mode == "shuffle":
                # Swap old and middle at random across reports, preserving current.
                take = tensor(np.random.default_rng(13).random(len(x)) < 0.5)
                x[take, :, 33:42] = base[take, :, 42:51]
                x[take, :, 42:51] = base[take, :, 33:42]
            if mode == "static":
                x[:, :, 27:30] = 0
            if mode == "silent":
                x[:, :, 30:33] = 0
            c = get("silent" if mode == "silent" else "full")
            p = np.mean([fit(x, c, y, tr, te, seed, mode) for seed in (827, 828, 829)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, p[:, -10:].sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
