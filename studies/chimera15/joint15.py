"""Paired multi-task experiments on the shared 17-frame encoder."""

import numpy as np
import pandas as pd
import torch
from sequence15 import EPOCHS, Change
from swing15 import DEST, load_forecasts, partition, round_weights, score
from torch import nn
from torch.nn import functional as F

GRID = {
    "only": (0, 0, 0),
    "direction": (1, 0, 0),
    "endpoint": (0, 0, 0.5),
    "win": (0, 0.25, 0),
    "all": (1, 0.25, 0.5),
    "strong": (2, 0.5, 1),
}
SEEDS = (315, 415, 515)


def loss(z, y, win, w, coeff):
    d, r, e = coeff

    def binary(i, t):
        return F.binary_cross_entropy_with_logits(z[:, i], t.float(), reduction="none")

    change = (y == 0) | (y == 2)
    primary = binary(0, change) * (y < 3)
    aux = d * binary(1, y == 2) * change + r * binary(2, win) + e * F.cross_entropy(z[:, 3:], y, reduction="none")
    return ((primary + aux) * w).mean()


def train(inputs, y, win, w, tr, te, seed, coeff, objective=loss, decode=None):
    torch.manual_seed(seed)
    model = Change(inputs[1].size(-1), inputs[0].size(-1), 17, True)
    model.out[-1] = nn.Linear(96, 8)
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    train_idx = torch.tensor(tr, device="cuda")
    test_idx = torch.tensor(te, device="cuda")

    def logits(idx):
        return model(*(a[idx] for a in inputs)).view(-1, 8)

    result = []
    for epoch in range(1, max(EPOCHS) + 1):
        model.train()
        for idx in train_idx[torch.randperm(len(tr), device="cuda")].split(384):
            value = objective(logits(idx), y[idx], None if win is None else win[idx], w[idx], coeff)
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        if epoch in EPOCHS:
            model.eval()
            with torch.no_grad():
                z = torch.cat([logits(idx) for idx in test_idx.split(512)])
                pred = torch.cat([z[:, :3].sigmoid(), z[:, 3:].softmax(1)], 1) if decode is None else decode(z, coeff)
                result.append(pred.cpu().numpy())
    return np.stack(result)


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, models = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    inputs = no_map(d, h, r, "cuda")
    args = [
        torch.tensor(v, device="cuda", dtype=t)
        for v, t in [(y, torch.long), (d.win.to_numpy(), torch.float), (round_weights(d), torch.float)]
    ]
    valid = labels < 3
    p = models["candidate"]["endpoint"][valid].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    rows = []
    for name, coeff in GRID.items():
        preds = np.full((len(SEEDS), len(EPOCHS), len(dev), 8), np.nan, dtype=np.float32)
        for fold in range(8):
            tr, te = partition(d, fold)
            for i, seed in enumerate(SEEDS):
                preds[i][:, te] = train(inputs, *args, tr, te, seed, coeff)
            print(name, fold, flush=True)
        assert np.isfinite(preds).all()
        np.testing.assert_allclose(preds[..., 3:].sum(-1), 1, atol=1e-6)
        np.save(DEST / f"joint-{name}.npy", preds)
        for epoch, q in zip(EPOCHS, preds.astype(float).mean(0), strict=True):
            rows.append(
                dict(
                    recipe=name,
                    epoch=epoch,
                    **score(dev[valid], (labels[valid] != 1).astype(int), (q[valid, 0] + base) / 2),
                )
            )
        table = pd.DataFrame(rows)
        table.to_csv(DEST / "joint.tmp", index=False)
        (DEST / "joint.tmp").replace(DEST / "joint.csv")
        print(table.tail(6).sort_values("brier").head(1).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
