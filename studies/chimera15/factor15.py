"""Joint five-way probability models with direct or conditional output layers."""

import numpy as np
import pandas as pd
import torch
from joint15 import SEEDS, train
from normalize15 import prepare
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts, partition, round_weights, weights
from torch.nn import functional as F


def decode(z, mode):
    if mode == "flat":
        return z[:, :5].softmax(1)
    end, winner, swing, up = z[:, :4].sigmoid().unbind(1)
    change = (1 - end) * swing
    return torch.stack([change * (1 - up), (1 - end) * (1 - swing), change * up, end * (1 - winner), end * winner], 1)


def objective(z, y, win, w, mode):
    if mode == "flat":
        return (w * F.cross_entropy(z[:, :5], y, reduction="none")).mean()
    end = y >= 3
    change = (y == 0) | (y == 2)
    target = torch.stack([end, y == 4, change, y == 2], 1)
    valid = torch.stack([torch.ones_like(end), end, ~end, change], 1)
    terms = F.binary_cross_entropy_with_logits(z[:, :4], target.to(z.dtype), reduction="none") * valid
    if mode == "extra":
        terms = terms * terms.new_tensor([1, 1, 2, 2])
    return (w * terms.sum(1)).mean()


def check():
    torch.manual_seed(15)
    z = torch.randn(5, 8, dtype=torch.float64, requires_grad=True)
    y = torch.arange(5)
    for mode in ["flat", "factor"]:
        p = decode(z, mode)
        torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]))
        loss = objective(z, y, None, torch.ones(5), mode)
        torch.testing.assert_close(loss, -p.diag().log().mean())
        grad = torch.autograd.grad(loss, z)[0]
        assert torch.isfinite(grad).all()
        if mode == "factor":
            assert not grad[:3, 1].any() and not grad[3:, 2:].any() and not grad[1, 3]
    print("Likelihood and gradient checks passed", flush=True)


def main():
    from coordinate14 import no_map
    from features14 import development

    check()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, models = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    inputs = no_map(d, h, r, "cuda")
    target = torch.tensor(y, dtype=torch.long, device="cuda")
    w = torch.tensor(round_weights(d), dtype=torch.float32, device="cuda")
    base = models["candidate"]["endpoint"]
    rows = []
    for scale in ["all", "raw"]:
        for mode in ["factor", "flat", "extra"]:
            name = f"{scale}-{mode}"
            pred = np.full((len(SEEDS), len(EPOCHS), len(dev), 5), np.nan, dtype=np.float32)
            for fold in range(8):
                tr, te = partition(d, fold)
                current = prepare(inputs, tr, scale) if scale == "all" else inputs
                for i, seed in enumerate(SEEDS):
                    pred[i][:, te] = train(current, target, None, w, tr, te, seed, mode, objective, decode)
                print(name, fold, flush=True)
            assert np.isfinite(pred).all()
            np.testing.assert_allclose(pred.sum(-1), 1, atol=1e-6)
            np.save(DEST / f"factor-{name}.npy", pred)
            for epoch, q in zip(EPOCHS, pred.astype(float).mean(0), strict=True):
                for share in [0.25, 0.5, 1]:
                    p = share * q + (1 - share) * base
                    rows.append(
                        dict(
                            recipe=name,
                            epoch=epoch,
                            share=share,
                            brier=weights(dev) @ np.square(p - np.eye(5)[labels]).sum(1),
                        )
                    )
            pd.DataFrame(rows).to_csv(DEST / "factor.tmp", index=False)
            (DEST / "factor.tmp").replace(DEST / "factor.csv")


if __name__ == "__main__":
    main()
