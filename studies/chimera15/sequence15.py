"""Direct conditional change models with optional interaction between ten player histories."""

import numpy as np
import pandas as pd
import torch
from swing15 import DEST, load_forecasts, partition, round_weights, score
from torch import nn

EPOCHS = (3, 5, 8, 12, 16, 22)
SEEDS = (15, 115, 215)


class Change(nn.Module):
    def __init__(self, width, context, frames, interact):
        super().__init__()
        self.frames = frames
        self.embed = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU())
        self.history = nn.GRU(64, 64, batch_first=True)
        self.exchange = nn.MultiheadAttention(64, 4, batch_first=True) if interact else None
        self.out = nn.Sequential(
            nn.Linear(256 + context, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.2), nn.Linear(96, 1)
        )

    def forward(self, c, x, alive):
        valid = alive.bool()
        h = self.embed(x[:, -self.frames :].transpose(1, 2).flatten(0, 1))
        z = self.history(h)[1][0].reshape(len(c), 10, 64)
        if self.exchange is not None:
            z = z + self.exchange(z, z, z, key_padding_mask=~valid, need_weights=False)[0]
        return self.readout(c, z, valid)

    def readout(self, c, z, valid):
        z = z.reshape(len(c), 2, 5, 64)
        mask = valid.reshape(len(c), 2, 5, 1)
        mean = (z * mask).sum(2) / mask.sum(2).clamp_min(1)
        peak = z.masked_fill(~mask, -1e6).amax(2).masked_fill(~mask.any(2), 0)
        return self.out(torch.cat([c, mean.flatten(1), peak.flatten(1)], 1)).flatten()


def train(
    inputs,
    target,
    w,
    tr,
    te,
    frames,
    interact,
    seed,
    factory=Change,
    objective=nn.functional.binary_cross_entropy_with_logits,
    checkpoints=EPOCHS,
    learning_rate=0.002,
):
    torch.manual_seed(seed)
    model = factory(inputs[1].size(-1), inputs[0].size(-1), frames, interact).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.03)
    train_idx = torch.tensor(tr, device="cuda")
    test_idx = torch.tensor(te, device="cuda")
    pred = []

    def logits(idx):
        return model(*(a[idx] for a in inputs))

    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        for idx in train_idx[torch.randperm(len(tr), device="cuda")].split(384):
            loss = objective(logits(idx), target[idx], weight=w[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                pred.append(torch.cat([logits(idx).sigmoid() for idx in test_idx.split(512)]).cpu().numpy())
    return np.stack(pred)


GRID = [
    (5, True, 1),
    (5, False, 1),
    (1, True, 1),
    (17, True, 1),
    (5, True, 0),
    (17, True, 0.5),
]


def run(
    grid=GRID,
    seeds=SEEDS,
    prefix="seq",
    table="sequence",
    transform=None,
    reweight=None,
    factories=None,
    objectives=None,
    prepare=None,
):
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, models = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    inputs = no_map(d, h, r, "cuda")
    print(torch.cuda.get_device_name(), [a.shape for a in inputs], flush=True)
    assert all(torch.isfinite(a).all() for a in inputs) and inputs[2].bool().any(1).all()
    target = torch.tensor(y != 1, device="cuda", dtype=torch.float32)
    valid = labels < 3
    frame = dev[valid]
    truth = (labels[valid] != 1).astype(int)
    p = models["candidate"]["endpoint"][valid].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    rows = [dict(recipe="pool18", **score(frame, truth, base))]
    for frames, interact, exponent, *variant in grid:
        name = f"{prefix}-{frames}-{int(interact)}-{exponent}"
        current = inputs
        if variant:
            name += "-" + variant[0]
            if transform is not None:
                current = transform(inputs, variant[0])
        w = torch.tensor(round_weights(d) ** exponent, device="cuda", dtype=torch.float32)
        preds = np.full((len(seeds), len(EPOCHS), len(dev)), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            tr = tr[y[tr] < 3]
            fitted = current if prepare is None else prepare(current, tr, variant[0])
            wt = w if reweight is None else reweight(w, tr, h, variant[0])
            for i, seed in enumerate(seeds):
                preds[i][:, te] = train(
                    fitted,
                    target,
                    wt,
                    tr,
                    te,
                    frames,
                    interact,
                    seed,
                    Change if factories is None else factories[variant[0]],
                    nn.functional.binary_cross_entropy_with_logits if objectives is None else objectives[variant[0]],
                )
            print(name, fold, flush=True)
        assert np.isfinite(preds).all()
        np.save(DEST / f"{name}.npy", preds)
        for epoch, q in zip(EPOCHS, preds.mean(0)[:, valid], strict=True):
            for frac in (1, 0.5):
                rows.append(dict(recipe=f"{name}-{epoch}-{frac}", **score(frame, truth, frac * q + (1 - frac) * base)))
        result = pd.DataFrame(rows).sort_values("brier")
        result.to_csv(DEST / f"{table}.tmp", index=False)
        (DEST / f"{table}.tmp").replace(DEST / f"{table}.csv")
        print(result.head(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
