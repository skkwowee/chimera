"""Match individual history to a future clip among teammates in the same round."""

import numpy as np
import pandas as pd
import torch
from equal15 import extra
from scene15 import Scene, main
from swing15 import DEST
from torch import nn
from torch.nn import functional as F
from transitions15 import targets

MODES = ("permuted", "individual", "similar", "delayed")


def features(h, idx):
    i = np.flatnonzero(idx >= 0)
    f = h[idx[i], 6:17]
    live = f[:, 1:, :, 5] > 0
    delta = np.diff(f[..., :3], axis=1)
    turn = np.abs((np.diff(f[..., 3], axis=1) + 180) % 360 - 180)
    x = np.stack([np.linalg.norm(delta, axis=-1) / 125, np.abs(delta[..., 2]) / 50, turn / 90, live], -1)
    clips = np.zeros((len(h), 2, 5, 10, 4), np.float32)
    clips[i] = np.where(live[..., None], x.clip(0, 2), 0).transpose(0, 2, 1, 3).reshape(-1, 2, 5, 10, 4)
    speed = np.linalg.norm(h[:, -1, :, :3] - h[:, -3, :, :3], axis=-1).reshape(-1, 2, 5)
    valid = (idx >= 0) & (h[:, -1, :, 5] > 0).all(1)
    assert np.isfinite(clips).all() and np.isfinite(speed).all()
    return clips, speed, valid


class Matcher(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        with torch.random.fork_rng(devices=[]):
            self.query = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 24))
            self.key = nn.Sequential(nn.Linear(40, 48), nn.SiLU(), nn.Linear(48, 24))

    def readout(self, c, z, valid):
        if self.training or getattr(self, "audit", False):
            self.past = F.normalize(self.query(z).reshape(-1, 2, 5, 24), dim=-1)
        return super().readout(c, z, valid)

    def scores(self, x):
        if self.mode == "delayed":
            x = F.pad(x[..., 4:, :], (0, 0, 4, 0))
        future = F.normalize(self.key(x.flatten(-2)), dim=-1)
        return self.past @ future.transpose(-1, -2) / 0.15


def margins(score, speed):
    # Correct pairing minus the score for exchanging the two future clips.
    own = score.diagonal(dim1=-2, dim2=-1)
    diff = own.unsqueeze(-1) + own.unsqueeze(-2) - score - score.transpose(-2, -1)
    a, b = torch.triu_indices(5, 5, 1, device=score.device)
    return diff[..., a, b], (speed[..., a] - speed[..., b]).abs() <= 50


def penalty(score, speed, valid, mode):
    diff, close = margins(score, speed)
    mask = close if mode == "similar" else torch.ones_like(close)
    return (F.softplus(-diff) * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1) * valid


def run():
    from features14 import development

    d, h, r, _ = development()
    _, idx = targets(d, h, r)
    x, s, v = features(h, idx)
    order = np.random.default_rng(1515).random(x.shape[:3]).argsort(2)
    altered = np.take_along_axis(x, order[..., None, None], axis=2)
    np.testing.assert_allclose(x.sum(2), altered.sum(2), atol=2e-6)
    clips, shuffle, speed, valid = [torch.as_tensor(t, device="cuda") for t in (x, altered, s, v)]
    del x, altered, h, r
    rows = []

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")
        data = shuffle if mode == "permuted" else clips

        def apply(model, batch, cost, t, states, outputs):
            aux = penalty(model.scores(data[batch]), speed[batch], valid[batch], mode)
            return base(model, batch, cost, t, states, outputs) + 0.2 * aux

        return apply

    @torch.no_grad()
    def audit(model, inputs, frame, y, train, test, seed):
        model.audit = True
        use = test[v[test]]
        assert np.isin(idx[use], test).all()
        b = torch.as_tensor(use, device="cuda")
        model(*(z[b] for z in inputs))
        diff, close = margins(model.scores(clips[b]), speed[b])
        wins = (diff > 0).float() + 0.5 * (diff == 0)
        for key, mask in [("all", torch.ones_like(close)), ("similar", close)]:
            rows.append((model.mode, seed, key, int(mask.sum()), float(wins[mask].sum())))
        model.audit = False

    main("clipmatch", MODES, extra=objective, factory=Matcher, save_players=True, after_fit=audit)
    out = pd.DataFrame(rows, columns=["recipe", "seed", "group", "pairs", "wins"])
    assert len(out) == len(MODES) * 3 * 8 * 2
    out = out.groupby(["recipe", "group", "seed"])[["pairs", "wins"]].sum().reset_index()
    out["accuracy"] = out.wins / out.pairs
    out.to_csv(DEST / "clipmatch_audit.csv", index=False)


def check():
    torch.manual_seed(21)
    score = torch.randn(4, 2, 5, 5, requires_grad=True)
    s = torch.rand(4, 2, 5) * 250
    valid = torch.tensor([True, False, True, True])
    order = [3, 0, 4, 2, 1]
    for mode in MODES:
        loss = penalty(score, s, valid, mode)
        torch.testing.assert_close(loss, penalty(score[:, :, order][:, :, :, order], s[:, :, order], valid, mode))
        assert loss[1] == 0
        grad = torch.autograd.grad(loss.sum(), score)[0]
        assert torch.isfinite(grad).all() and not grad[1].any()
    diff, _ = margins(torch.eye(5).expand(4, 2, 5, 5), s)
    assert (diff == 2).all()
    print("Clip assignment checks passed", flush=True)


if __name__ == "__main__":
    check()
    run()
