"""Cross-term controls for the two directions of each live combat pair.
Change which residuals meet without changing their marginal weights."""

import numpy as np
from crocoiteeuclasestridecredit16 import ROOT, SEEDS, data, development, g, rotate, sample, torch, train

FILE = ROOT / "crocoiteeuclaseduelistnet-local.npz"
MODES = ("one", "two", "four", "absolute", "low", "independent", "wrong", "team", "direct")


def objective(hp, truth, mode):
    y = torch.as_tensor(truth[..., 0], device="cuda")
    health = torch.as_tensor(np.abs(hp), device="cuda")
    order = rotate(hp != 0)[:, :5]
    assert np.array_equal(np.take_along_axis(hp[:, :5] != 0, order, 1), hp[:, :5] != 0)
    idx = torch.as_tensor(order, device="cuda")
    weight = {"two": 2, "four": 4, "low": 0.5}.get(mode, 1.0)

    def loss(ix, hazard, logits):
        h = hazard[..., 0]
        credit = h / h.sum(3, keepdim=True).clamp_min(1e-12)
        residual = logits[..., 0].sigmoid().unsqueeze(3) * credit - y[ix]
        if mode in ("absolute", "low"):
            residual = residual * health[ix].unsqueeze(3)
        a, b = residual.reshape(*ix.shape, 2, 5, 5).unbind(2)
        if mode == "independent":
            return weight * residual.square().sum() / 20
        if mode == "team":
            delta = a.sum((2, 3)) - b.sum((2, 3))
        else:
            rev = b.transpose(-1, -2)
            if mode == "wrong":
                rev = rev.gather(2, idx[ix].unsqueeze(3).expand_as(rev))
            delta = a - rev
        return weight * delta.square().sum() / 20

    return loss


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, _, t, u = data(z)
    out = {}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            fn = objective(hp, truth, mode)
            forecasts = []
            for seed in SEEDS:
                v = train(
                    x,
                    y,
                    mask,
                    hp,
                    tr[:, i],
                    te[:, i],
                    (0.25, 0, 0),
                    seed,
                    heads=3 if mode == "direct" else None,
                    edge_loss=fn,
                    attribution=True,
                )[t, u]
                np.testing.assert_allclose(v[:, 3:].reshape(-1, 5, 3).sum(1), v[:, :3], atol=1e-6)
                forecasts.append(v)
            out[split + "_" + mode] = np.mean(forecasts, axis=0)
            out[split + "_" + mode + "_seed"] = np.stack(forecasts)[:, :, :3]
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
