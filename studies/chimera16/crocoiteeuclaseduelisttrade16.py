"""Train first kill and return death separately or as a conditional split.
Only training sees which players got the kill. At inference marginalize."""

import numpy as np
from crocoiteeuclaseduelistnet16 import FILE as NET
from crocoiteeuclaseduelistnet16 import ROOT, SEEDS, data, development, g, objective, sample, torch, train

FILE = ROOT / "crocoiteeuclaseduelisttrade-local.npz"
MODES = ("full", "seven", "branch", "plain", "free")


def conditional(y, base):
    labels = torch.as_tensor(y, device="cuda")

    def loss(ix, hazard, logits):
        trade = labels[ix][..., 6]
        kill = labels[ix][..., 2]
        odds = logits[..., 6] - logits[..., 5]
        value = torch.nn.functional.binary_cross_entropy_with_logits(odds, trade, weight=kill, reduction="sum") / 180
        return value if base is None else value + base(ix, hazard, logits)

    return loss


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, _, t, u = data(z)
    np.testing.assert_array_equal(y[:, :, 2], y[:, :, 5] + y[:, :, 6])
    out = dict(y=y[t, u, :7])
    with np.load(NET) as n:
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            for mode in MODES:
                cond = mode in ("branch", "free")
                base = objective(hp, truth, "one") if mode not in ("plain", "free") else None
                fn = conditional(y, base) if cond else base
                heads = 5 if cond else (None if mode == "full" else 7)
                forecasts = []
                for seed in SEEDS:
                    v = train(
                        x, y, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed, heads=heads, edge_loss=fn, outputs=7
                    )[t, u]
                    if cond:
                        a, b = v[:, 5].copy(), v[:, 6].copy()
                        p = b * (1 - a) / (b * (1 - a) + a * (1 - b)).clip(1e-20)
                        v[:, 6] = p * v[:, 2]
                        v[:, 5] = v[:, 2] - v[:, 6]
                    forecasts.append(v)
                avg = np.mean(forecasts, axis=0)
                if mode == "full":
                    np.testing.assert_allclose(avg[:, :3], n[key + "one"][:, :3], atol=1e-6)
                out[key + mode] = avg
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
