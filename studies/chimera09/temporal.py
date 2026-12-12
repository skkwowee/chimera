"""Fixed-budget pair-set forecast. Inputs follow cycle.dataset()."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

SEEDS = (17, 41, 83)


def transform(x, m):
    # No future positions or labels. Mask roster at the prediction time.
    x = np.asarray(x, np.float32)
    assert x.shape[1:] == (9, 5, 3)
    i, j = np.triu_indices(5, 1)
    live = x[:, -1, :, 2] > 0
    valid = live[:, i] & live[:, j]
    assert valid.any(1).all() and np.isfinite(x).all()
    d = np.linalg.norm(x[:, :, i, :2] - x[:, :, j, :2], axis=-1).transpose(0, 2, 1)
    d = d * valid[..., None]
    # Canonical numerical reduction order even across permutations with ties.
    order = np.lexsort(d.transpose(2, 0, 1), axis=1)
    d = np.take_along_axis(d, order[..., None], axis=1)
    valid = np.take_along_axis(valid, order, axis=1)
    edges = np.concatenate([d, 10 * np.diff(d, axis=2)], axis=2)
    ctx = np.column_stack([m[:, 2], live.sum(1) / 5, (m[:, 1] - m[:, 0]) / 1024])
    return tuple(torch.tensor(t, dtype=torch.float32) for t in (edges, valid, ctx))


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(67, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, e, v, c):
        h = self.encoder(e)
        avg = (h * v[:, :, None]).sum(1) / v.sum(1, keepdim=True)
        mx = h.masked_fill(~v.bool()[:, :, None], -torch.inf).amax(1)
        return self.head(torch.cat([avg, mx, c], dim=1)).flatten()


def train(inputs, y, g, train_ids, seed, freeze):
    torch.manual_seed(seed)
    model = Predictor()
    if freeze:
        model.encoder.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.003)
    rng = np.random.default_rng(seed)
    weights = np.zeros(len(g), float)
    for mid in train_ids:
        mask = g == mid
        weights[mask] = 1.0 / mask.sum()
    batches = rng.choice(len(g), size=(240, 192), p=weights / weights.sum())
    assert np.isin(g[batches], train_ids).all()
    labels = torch.as_tensor(y, dtype=torch.float32)
    for idx in batches:
        logits = model(*(q[idx] for q in inputs))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def score(net, x):
    return torch.cat([net(*(q[k : k + 512] for q in x)).sigmoid() for k in range(0, len(x[0]), 512)]).numpy()


def restore(path):
    model = Predictor()
    with np.load(path, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return model.eval()


def ensemble(root, x, m, kind="learned"):
    z = transform(x, m)
    return np.mean(
        [score(restore(Path(root) / f"{kind}_{s}.npz"), z).astype(float) for s in SEEDS],
        axis=0,
    )
