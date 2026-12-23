"""Can velocity extrapolation anticipate the next peek?
Compare direction reversal, observation alone and each actor moving alone."""

import numpy as np
from crocoiteopalray16 import FILE as RAY
from crocoiteopaltrack16 import ROOT, context, development, edges, features, fit, g, sample, targets, torch, update

FILE = ROOT / "crocoiteopalpeek-duel-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = update(z, targets(z), 32)
    s = b["s"]
    board = context(z, b)
    base = make("full")
    aim = features(z, s)[0].reshape(len(s), 50, 2, 10)[:, :, :, :4].reshape(len(s), 50, 8)
    p, w = edges()
    with np.load(RAY) as f:
        np.testing.assert_array_equal(s, f["s"])
        rays = f["out"][:, p, w].astype("f")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("zero", "both", "reverse", "attacker", "target", "split"):
            if split != "strict" and mode in ("attacker", "target"):
                continue
            index = dict(zero=0, both=0, reverse=1, attacker=2, target=3, split=0)[mode]
            line = rays[:, :, index] * (mode != "zero")
            single = rays[:, :, 2:].reshape(len(s), 50, 6) * (mode == "split")
            x = np.concatenate([base, aim, line, line * base[:, :, 24:25], line * base[:, :, 25:26], single], 2).astype(
                "f"
            )
            b[split + "_" + mode] = fit(x, board, b, tr[:, s], te[:, s], 845, "local")
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
