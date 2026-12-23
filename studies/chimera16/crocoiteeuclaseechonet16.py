"""Split off health loss not allocated to opposing gun events."""

import numpy as np
from crocoiteeuclaseduelistnet16 import ROOT, SEEDS, data, development, g, rotate, sample, torch, train

FILE = ROOT / "crocoiteeuclaseechonet-local.npz"
MODES = ("aux", "subtract", "detach", "share", "split", "wrong")


def objective(truth, mode, lab):
    y = torch.as_tensor(truth[..., 0], device="cuda")
    labels = torch.as_tensor(lab, device="cuda")

    def loss(ix, hazard, logits):
        h = hazard[..., 0]
        credit = h / h.sum(3, keepdim=True).clamp_min(1e-12)
        p = logits[..., 0].sigmoid()
        r = logits[..., 19].sigmoid()
        extra = 0
        if mode == "share":
            p = p * (1 - r)
            extra = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logits[..., 19], labels[ix][..., 19], weight=labels[ix][..., 0], reduction="sum"
                )
                / 180
            )
        elif mode in ("subtract", "wrong", "detach"):
            p = (p - (r.detach() if mode == "detach" else r)).clamp_min(0)
        residual = p.unsqueeze(3) * credit - y[ix]
        a, b = residual.reshape(*ix.shape, 2, 5, 5).unbind(2)
        return (a - b.transpose(-1, -2)).square().sum() / 20 + extra

    return loss


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, _, t, u = data(z)
    gun = truth[..., 0].sum(2)
    rest = np.maximum(0, y[:, :, 0] - gun)
    out = dict(rest=rest[t, u])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            lab = y.copy()
            lab[:, :, 19] = rest
            if mode == "share":
                lab[:, :, 19] = rest / y[:, :, 0].clip(1e-8)
            if mode == "split":
                lab[:, :, 0] = gun
            if mode == "wrong":
                lab[:, :, 19] = np.take_along_axis(rest, rotate(hp != 0), 1)
            fn = objective(truth, mode, lab)
            forecasts = []
            for seed in SEEDS:
                v = train(
                    x,
                    lab,
                    mask,
                    hp,
                    tr[:, i],
                    te[:, i],
                    (0.25, 0, 0),
                    seed,
                    heads=19 if mode == "share" else None,
                    edge_loss=fn,
                    outputs=20,
                )[t, u]
                if mode == "split":
                    v[:, 0] = (v[:, 0] + v[:, 19]).clip(max=1)
                if mode == "share":
                    v[:, 19] *= v[:, 0]
                forecasts.append(v[:, [0, 1, 2, 19]])
            out[split + "_" + mode] = np.mean(forecasts, axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
