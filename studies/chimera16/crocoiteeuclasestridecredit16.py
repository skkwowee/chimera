"""Fit marginal risk with optional credit assignment to living rivals.
Per-player predictions remain the original noisy-OR readout."""

import numpy as np
from crocoiteeuclasecuesource16 import FILE as BASE
from crocoiteeuclasecuesource16 import (
    GRID,
    KIT,
    ROOT,
    SEEDS,
    STATE,
    design,
    development,
    extra,
    g,
    history,
    rotate,
    sample,
    torch,
    train,
    variants,
)
from crocoiteeuclasestridelabel16 import FILE as LABEL

FILE = ROOT / "crocoiteeuclasestridecredit-local.npz"
MODES = ("base", "direct", "source", "light", "wrong", "paired", "swing")


def loss_fn(target, mode):
    if mode in ("base", "direct"):
        return None
    labels = torch.as_tensor(target, device="cuda")

    def loss(ix, hazard, logits):
        y = labels[ix]
        h = hazard[..., :3]
        credit = h / h.sum(3, keepdim=True).clamp_min(1e-12)
        assigned = logits[..., :3].sigmoid().unsqueeze(3) * credit
        if mode == "swing":
            # Each side's received damage, matched to its opposing edge.
            # Targets are in fractions of each victim's current HP.
            err = (assigned[..., 0] - y[..., 0]).reshape(*ix.shape, 2, 5, 5)
            return 0.25 * (err[:, :, 0] - err[:, :, 1].transpose(-1, -2)).square().sum() / 20
        if mode == "paired":
            risk = assigned.reshape(*ix.shape, 2, 5, 5, 3)
            # A's kill and B's death should agree on the same edge.
            diff = risk[..., 1] - risk.flip(2).transpose(3, 4)[..., 2]
            return 0.25 * diff.square().sum() / 20
        penalty = -(credit.clamp_min(1e-10).log() * y).sum() / 180
        return (0.25 if mode == "light" else 1.0) * penalty

    return loss


def data(z):
    with np.load(GRID) as b, np.load(KIT) as kit, np.load(STATE) as a, np.load(LABEL) as labels:
        t, u, ok = b["t"], b["u"], b["live"]
        ix = np.unique(t, return_index=True)[1]
        q, j = b["q"][ix], b["j"][ix]
        i = b["s"][q]
        np.testing.assert_array_equal(b["s"], a["s"])
        hp = (a["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")
        x = design(b, kit, "combined")
        h = history(z, b)
        base = variants(z, b, h, x)("clean")
        full = np.zeros((len(i), 10, 5, base.shape[2]), "f")
        full[t, u] = base
        mask = np.zeros(full.shape[:3], bool)
        mask[t, u] = ok
        y = np.zeros((len(i), 10, 20), "f")
        y[t, u, :10] = b["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        y[t, u, 10:] = extra(b, z)
        truth = np.zeros((*mask.shape, 3), "f")
        truth[t, u] = labels["y"][:, :, :3]
        wrong = np.zeros_like(truth)
        wrong[t, u] = np.take_along_axis(truth[t, u], rotate(ok)[:, :5, None], axis=1)
        assert not wrong[~mask].any()
        kill = truth[:, :, :, 2].reshape(-1, 2, 5, 5)
        death = truth[:, :, :, 1].reshape(-1, 2, 5, 5)
        np.testing.assert_array_equal(kill, death[:, ::-1].transpose(0, 1, 3, 2))
    return full, y, mask, hp, i, truth, wrong, t, u


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, wrong, t, u = data(z)
    out = {}
    with np.load(BASE) as f:
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in MODES:
                fn = loss_fn(wrong if mode == "wrong" else truth, mode)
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
                    if mode == "base":
                        np.testing.assert_array_equal(v[:, :3], f[split + "_clean" + str(seed)])
                    np.testing.assert_allclose(v[:, 3:].reshape(-1, 5, 3).sum(1), v[:, :3], atol=1e-6)
                    forecasts.append(v)
                out[split + "_" + mode] = np.mean(forecasts, axis=0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
