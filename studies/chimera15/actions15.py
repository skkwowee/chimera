"""Auxiliary forecasts for observed player actions with masked labels."""

import numpy as np
import pandas as pd
import torch
from sequence15 import EPOCHS, Change
from swing15 import DEST, load_forecasts, partition, round_weights, score
from torch import nn
from torch.nn import functional as F

SEEDS = (315, 415, 515)
GRID = {
    "control": (0, 0, 5),
    "light": (0.25, 0, 5),
    "equal": (1, 0, 5),
    "strong": (3, 0, 5),
    "movement": (1, 0, 3),
    "posture": (1, 3, 5),
}


class Actions(Change):
    def __init__(self):
        super().__init__(76, 55, 17, True)
        self.action = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 5))

    def readout(self, c, z, valid):
        return super().readout(c, z, valid), self.action(z)


def action_loss(z, y, start, end):
    y = y[..., start:end]
    mask = y >= 0
    values = F.binary_cross_entropy_with_logits(z[..., start:end], y.clamp_min(0), reduction="none")
    return (values * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)


def train(inputs, y, actions, w, tr, te, seed, setting, factory=Actions):
    torch.manual_seed(seed)
    model = factory().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    scale, start, end = setting
    tr = torch.tensor(tr, device="cuda")
    te = torch.tensor(te, device="cuda")

    def forward(idx):
        return model(*(a[idx] for a in inputs))

    pred = []
    for epoch in range(1, max(EPOCHS) + 1):
        model.train()
        for idx in tr[torch.randperm(len(tr), device="cuda")].split(384):
            z, aux = forward(idx)
            primary = F.binary_cross_entropy_with_logits(z, y[idx], reduction="none")
            loss = ((primary + scale * action_loss(aux, actions[idx], start, end)) * w[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        if epoch in EPOCHS:
            model.eval()
            with torch.no_grad():
                a, b = zip(*(forward(idx) for idx in te.split(512)), strict=True)
                pred.append(torch.cat(a).sigmoid().cpu().numpy())
                if epoch == 12:
                    player = torch.cat(b).sigmoid().cpu().numpy()
    return np.stack(pred), player


def main(grid=GRID, prefix="actions", factories=None):
    from coordinate14 import no_map
    from features14 import ROOT, development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, models = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    inputs = no_map(d, h, r, "cuda")
    actions = np.concatenate([np.load(folder / "behavior.npy") for folder in [ROOT, ROOT / "extra"]])
    assert actions.shape == (len(d), 10, 5) and np.isin(actions, [-1, 0, 1]).all()
    assert not ((actions >= 0).any(2) & (h[:, -1, :, 5] <= 0)).any()
    args = [torch.tensor(a, device="cuda", dtype=torch.float32) for a in [y != 1, actions, round_weights(d)]]
    valid = labels < 3
    p = models["candidate"]["endpoint"][valid].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    rows = [dict(recipe="pool18", **score(dev[valid], (labels[valid] != 1).astype(int), base))]
    player_prefix = "players" if prefix == "actions" else prefix + "players"
    for name, setting in grid.items():
        pred = np.full((3, len(EPOCHS), len(dev)), np.nan)
        player = np.full((3, len(dev), 10, 5), np.nan, dtype=np.float32)
        for fold in range(8):
            tr, te = partition(d, fold)
            tr = tr[y[tr] < 3]
            for i, seed in enumerate(SEEDS):
                pred[i][:, te], player[i, te] = train(
                    inputs, *args, tr, te, seed, setting, Actions if factories is None else factories[name]
                )
            print(name, fold, flush=True)
        assert np.isfinite(pred).all() and np.isfinite(player).all()
        key = prefix + "-17-1-1-" + name
        np.save(DEST / f"{key}.npy", pred)
        if setting[0]:
            np.save(DEST / f"{player_prefix}-{name}.npy", player.mean(0))
        for epoch, q in zip(EPOCHS, pred.mean(0)[:, valid], strict=True):
            for f in (1, 0.5):
                rows.append(
                    dict(
                        recipe=f"{key}-{epoch}-{f}",
                        **score(dev[valid], (labels[valid] != 1).astype(int), f * q + (1 - f) * base),
                    )
                )
        pd.DataFrame(rows).to_csv(DEST / f"{prefix}.tmp", index=False)
        (DEST / f"{prefix}.tmp").replace(DEST / f"{prefix}.csv")


if __name__ == "__main__":
    main()
