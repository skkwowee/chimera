"""Jointly predict each active player's transition and the change in team advantage."""

import numpy as np
import pandas as pd
import torch
from sequence15 import Change
from swing15 import DEST, load_forecasts, partition, round_weights, score
from torch import nn
from torch.nn import functional as F

SEEDS = (315, 415, 515)
MODES = ("control", "shuffle", "status", "transition", "feedback")


def targets(d, h, r):
    keys = ["series", "demo", "round", "seconds"]
    idx = d.set_index(keys).index.get_indexer(d.assign(seconds=d.seconds + 5).set_index(keys).index)
    i = np.flatnonzero(idx >= 0)
    j = idx[i]
    np.testing.assert_array_equal(h[i, -1], h[j, 6])
    np.testing.assert_array_equal(d.fold.to_numpy()[i], d.fold.to_numpy()[j])
    result = np.full((len(d), 10, 2), -1, dtype=np.int64)
    active = h[i, -1, :, 5] > 0
    for k, t in enumerate([10, 16]):
        present = h[j, t, :, 5] > 0
        assert not (present & ~active).any()
        moved = np.linalg.norm(h[j, t, :, :3] - h[i, -1, :, :3], axis=-1)
        gap = (r[j, t, :, 2] - r[i, -1, :, 2]) * 1500
        state = np.select([~present, moved < 100, gap < -100, gap > 100], [0, 1, 2, 3], default=4)
        result[i, :, k] = np.where(active, state, -1)
    return result, idx


def shuffled(labels):
    # Permute whole trajectories among currently active players on the same team.
    rng = np.random.default_rng(1515)
    a = labels.reshape(-1, 5, 2)
    mask = a[:, :, 0] >= 0
    order = np.argsort(np.where(mask, rng.random(mask.shape), 2), axis=1)
    rank = mask.cumsum(1) - 1
    indices = np.take_along_axis(order, rank, axis=1)
    b = np.where(mask[..., None], np.take_along_axis(a, indices[..., None], axis=1), -1)
    np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(b, axis=1))
    return b.reshape(labels.shape)


class Transitions(Change):
    def __init__(self, mode):
        super().__init__(76, 55, 17, True)
        self.mode = mode
        self.player = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 10))
        self.update = nn.Linear(10, 64, bias=False)
        nn.init.zeros_(self.update.weight)

    def readout(self, c, z, valid):
        logits = self.player(z).reshape(-1, 10, 2, 5)
        if self.mode == "feedback":
            z = z + self.update(logits.softmax(-1).flatten(2))
        return super().readout(c, z, valid), logits


def auxiliary(logits, t, mode):
    if mode == "status":
        logits = torch.stack([logits[..., 0], logits[..., 1:].logsumexp(-1)], -1)
        t = t.clamp_max(1)
    loss = F.cross_entropy(logits.flatten(0, 2), t.flatten(), ignore_index=-1, reduction="none").reshape_as(t)
    return loss.sum((1, 2)) / (t >= 0).sum((1, 2)).clamp_min(1)


def fit(inputs, w, y, labels, tr, te, seed, mode):
    torch.manual_seed(seed)
    model = Transitions(mode).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    tr = torch.tensor(tr, device="cuda")
    te = torch.tensor(te, device="cuda")

    def forward(idx):
        return model(*(a[idx] for a in inputs))

    for _ in range(12):
        for idx in tr[torch.randperm(len(tr), device="cuda")].split(384):
            z, logits = forward(idx)
            loss = F.binary_cross_entropy_with_logits(z, y[idx], reduction="none")
            if mode != "control":
                loss = loss + 0.5 * auxiliary(logits, labels[idx], mode)
            opt.zero_grad(set_to_none=True)
            (loss * w[idx]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
    model.eval()
    with torch.no_grad():
        change, players = zip(*(forward(idx) for idx in te.split(512)), strict=True)
        return torch.cat(change).sigmoid().cpu().numpy(), torch.cat(players).softmax(-1).cpu().numpy()


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, m = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    a, idx = targets(d, h, r)
    assert (y[idx >= 0] < 3).all()
    print("Linked", sum(idx >= 0), len(idx), flush=True)
    inputs = no_map(d, h, r, "cuda")
    w = torch.tensor(round_weights(d), device="cuda", dtype=torch.float32)
    t = torch.tensor(y != 1, device="cuda", dtype=torch.float32)
    valid = labels < 3
    p = m["candidate"]["endpoint"][valid].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    rows = []
    for mode in MODES:
        aux = torch.tensor(shuffled(a) if mode == "shuffle" else a, device="cuda")
        pred = np.full((3, len(dev)), np.nan)
        players = np.full((3, len(dev), 10, 2, 5), np.nan, dtype=np.float32)
        for fold in range(8):
            tr, te = partition(d, fold)
            tr = tr[y[tr] < 3]
            linked = idx[tr]
            assert np.isin(linked[linked >= 0], partition(d, fold)[0]).all()
            for i, seed in enumerate(SEEDS):
                pred[i, te], players[i, te] = fit(inputs, w, t, aux, tr, te, seed, mode)
            print(mode, fold, flush=True)
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(players.sum(-1), 1, atol=1e-6)
        np.savez(DEST / f"transitions-{mode}.npz", change=pred, players=players.mean(0))
        rows.append(
            dict(recipe=mode, **score(dev[valid], (labels[valid] != 1).astype(int), (base + pred.mean(0)[valid]) / 2))
        )
        pd.DataFrame(rows).to_csv(DEST / "transitions.csv", index=False)


if __name__ == "__main__":
    main()
