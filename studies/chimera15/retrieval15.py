"""Contrast observed ten-player futures with other real continuations in the training batch."""

import numpy as np
import torch
from equal15 import extra
from scene15 import Scene, main
from swing15 import DEST
from torch import nn
from torch.nn import functional as F
from transitions15 import targets

MODES = ("rolled", "retrieve", "sameoutcome", "earlyclip")


def clips(h, idx):
    i = np.flatnonzero(idx >= 0)
    f = h[idx[i], 6:17]
    np.testing.assert_array_equal(f[:, 0], h[i, -1])
    alive = f[..., 5] > 0
    assert not (~alive[:, :-1] & alive[:, 1:]).any()
    step = np.diff(f[..., :3], axis=1)
    turn = np.abs((np.diff(f[..., 3], axis=1) + 180) % 360 - 180)
    features = np.stack([np.linalg.norm(step, axis=-1) / 125, np.abs(step[..., 2]) / 50, turn / 90], -1).clip(0, 2)
    features = np.where(alive[:, 1:, :, None], features, 0)
    # Preserve timing, remove absolute coordinates, player identity and map.
    x = np.concatenate([features, alive[:, 1:, :, None]], -1).reshape(-1, 10, 2, 5, 4)
    out = np.zeros((len(h), 10, 2, 8), np.float32)
    out[i] = np.concatenate([x.mean(3), x.std(3)], -1)
    assert np.isfinite(out).all()
    return out, (idx >= 0) & (h[:, -1, :, 5] > 0).all(1)


class Retrieval(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        with torch.random.fork_rng(devices=[]):
            self.query = nn.Sequential(nn.Linear(256, 96), nn.SiLU(), nn.Linear(96, 48))
            self.key = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 48))

    def readout(self, c, z, valid):
        if self.training or getattr(self, "audit", False):
            team = z.view(-1, 2, 5, 64)
            self.past = F.normalize(self.query(torch.cat([team.mean(2), team.amax(2)], -1).flatten(1)), dim=-1)
        return super().readout(c, z, valid)

    def encode(self, clip):
        if self.mode == "earlyclip":
            clip = F.pad(clip[:, :4], (0, 0, 0, 0, 0, 6))
        return F.normalize(self.key(clip.flatten(1)), dim=-1)


def contrast(past, future, valid, y, mode):
    if mode == "rolled":
        future = future.clone()
        future[valid] = future[valid].roll(1, 0)
    score = past @ future.T / 0.15
    allowed = valid[None, :].expand_as(score)
    if mode == "sameoutcome":
        allowed = allowed & (y[:, None] == y[None, :])
    # Give masked rows a finite diagonal even for an empty eligible batch.
    ix = torch.arange(len(y), device=y.device)
    allowed = allowed | torch.eye(len(y), dtype=torch.bool, device=y.device)
    return F.cross_entropy(score.masked_fill(~allowed, -1e4), ix, reduction="none") * valid


def run():
    from features14 import development

    d, h, r, _ = development()
    _, idx = targets(d, h, r)
    x, valid = clips(h, idx)
    print("Full-roster linked rows", valid.sum(), flush=True)
    data = torch.as_tensor(x, device="cuda")
    eligible = torch.as_tensor(valid, device="cuda")
    del h, r, x

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, states, outputs):
            value = base(model, batch, cost, t, states, outputs)
            aux = contrast(model.past, model.encode(data[batch]), eligible[batch], t[batch], mode)
            return value + 0.08 * aux

        return apply

    @torch.no_grad()
    def audit(model, inputs, frame, y, train, test, seed):
        # Held-out retrieval never contributes to fitting or to team forecasts.
        model.audit = True
        rows = test[valid[test]]
        assert np.isin(idx[rows], test).all()
        q = []
        for b in torch.as_tensor(rows, device="cuda").split(384):
            model(*(v[b] for v in inputs))
            q.append(model.past)
        score = (torch.cat(q) @ model.encode(data[rows]).T).cpu().numpy()
        meta = frame.iloc[rows]
        demo = meta.demo.to_numpy()
        rd = meta["round"].to_numpy()
        sec = meta.seconds.to_numpy()
        mask = (
            (demo[:, None] == demo[None, :]) & (rd[:, None] != rd[None, :]) & (abs(sec[:, None] - sec[None, :]) <= 10)
        )
        win = (score.diagonal()[:, None] > score) + 0.5 * (score.diagonal()[:, None] == score)
        for group, use in [("clock", mask), ("matched", mask & (y[rows, None] == y[rows][None, :]))]:
            count = use.sum(1)
            keep = count > 0
            ranks = (use * win).sum(1)[keep] / count[keep]
            records.append((model.mode, seed, int(meta.fold.iloc[0]), group, len(ranks), ranks.sum()))
        model.audit = False

    records = []
    main("retrieval", MODES, extra=objective, factory=Retrieval, save_players=True, after_fit=audit)
    import pandas as pd

    pd.DataFrame(records, columns=["recipe", "seed", "fold", "group", "windows", "wins"]).to_csv(
        DEST / "retrieval_ranks.csv", index=False
    )


def check():
    torch.manual_seed(17)
    valid = torch.tensor([True, True, False, True])
    y = torch.tensor([0, 1, 1, 0])
    for mode in MODES:
        q = torch.eye(4, requires_grad=True)
        v = contrast(q, q, valid, y, mode)
        assert v[2] == 0 and torch.isfinite(v).all()
        if mode == "sameoutcome":
            assert v[1] == 0
        assert not contrast(q, q, ~torch.ones_like(valid), y, mode).any()
        v.sum().backward()
        assert torch.isfinite(q.grad).all() and not q.grad[2].any()
        model = Retrieval(mode)
        p = torch.randn(3, 10, 2, 8)
        if mode == "earlyclip":
            b = p.clone()
            b[:, 4:] = 999
            torch.testing.assert_close(model.encode(p), model.encode(b))
    print("Retrieval checks passed", flush=True)


if __name__ == "__main__":
    check()
    run()
