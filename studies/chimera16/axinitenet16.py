"""Axinite. Forecast who shoots whom, surviving trades and round prospects.

The joint casualty model and site objectives are unchanged. For each
living ordered pair, combine separate sender and recipient logits with
a nonlinear interaction of estimated sight lines, aim trajectories
and prior damage. Train all six pair labels jointly. Each control
refits completely. Flat drops pair features. Swap assigns the next
live opponent's pair features while holding both player encodings fixed.
Spectator forecasts on development games only.
"""

import time

import numpy as np
import torch
from axinitepair16 import CACHE, J, load
from ilmeniteten16 import indices
from jaspernet16 import BATCH, SEEDS, STEPS, targets, tensor
from jaspernet16 import Net as Parent
from selenitegear16 import SPLITS, transfer
from torch.nn import functional as F
from tourmalinitenet16 import features

MAIN = ("directed", "flat", "swap", "nofuture")
TEST = ("static", "nowall", "nohp", "motion", "silent", "wrong", "solo", "noevent")


def path(s, k):
    return CACHE / f"axinitenet-{s}-{k}-local.npz"


def pair(z, key):
    e = z["edge"].copy()
    if key == "swap":
        ix = indices(z["ten_live"])[:, J] % 5
        e = np.take_along_axis(e, ix[:, :, :, None], axis=2)
    if key == "flat":
        e[:] = 0
    if key == "static":
        e[:, :, :, 13:23] = 0
    if key == "nowall":
        e[:, :, :, 5:23] = 0
    if key == "nohp":
        e[:, :, :, 23:] = 0
    return tensor(e.astype("f"))


class Net(Parent):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.final = torch.nn.Parameter(torch.randn(n, 32, 24, device=self.final.device) * 0.2 / 32**0.5)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 24, device=self.final.device))
        self.prior = torch.cat([self.prior, tensor(np.array([-1, -2, -2, -1, -2, -2] * 2, "f"))])

        def mat(d, l):
            return torch.nn.Parameter(torch.randn(n, d, l, device=self.final.device) * 0.5 / d**0.5)

        self.from_to = mat(32, 12)
        self.geom = mat(25, 16)
        self.end = mat(16, 6)
        self.init = tensor(np.array([-4, -3, -4, -4, -6, -6], "f"))

    def forward(self, x, graph, live, ally, rel):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 10, 32)
        a, b = (graph @ f).split(10, 2)
        use = self.key != "solo"
        h = F.silu(torch.cat([f, a * use, b * use], -1).flatten(1, 2) @ self.mix)
        logits = (h @ self.final + self.prior + 4 * self.bias).view(n, m, 10, 24)

        def pool(mask):
            return (h.view(n, m, 10, 32) * mask[..., None]).sum(2) / 4

        win = torch.cat([pool(live & ally), pool(live & ~ally)], -1) @ self.win
        lead = (h @ self.open).view(n, m, 10) - 1.5
        first = F.pad(lead.masked_fill(~live, -1.0e4), (0, 1)).log_softmax(-1)
        joint = (h @ self.q).view(n, m, 10, 8) @ (h @ self.k).view(n, m, 10, 8).transpose(2, 3) / 8**0.5
        edge = graph[:, :, :10] - graph[:, :, 10:]
        extra = self.pair[..., 0] * self.side + self.pair[..., 1] * edge + self.pair[..., 2] * edge.transpose(2, 3)
        score = (h @ self.rest).view(n, m, 1, 10) - 2.8
        sender, receiver = (h @ self.from_to).view(n, m, 2, 5, 12).split(6, 4)
        q = F.silu(rel.flatten(1, 3) @ self.geom) @ self.end
        pred = sender.unsqueeze(4) + receiver.flip(2).unsqueeze(3) + q.view(n, m, 2, 5, 5, 6) + self.init
        return logits, win.squeeze(-1), first, score + joint + 4 * extra * use, pred.view(n, m, 10, 5, 6)


def fit(x, rel, valid, edge_y, g, live, ally, y, win, branch, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS * 2 if key == "long" else STEPS, BATCH)) for a in tr]))
    drop = dict(full=0, light=0.12, heavy=0.45).get(key, 0.28)
    width = x.shape[2]
    prob = torch.ones((1, 1, 1, width), device=x.device) * drop
    if key == "bodyonly":
        prob[:, :, :, 42:] = 0
    if key == "historyonly":
        prob[:, :, :, :42] = 0

    def forward(k):
        f = ((x[k] - mean) * scale).clamp(-4, 4)
        if net.training:
            keep = torch.rand((n, k.shape[1], 10 if key == "actor" else 1, width), device=x.device) >= prob
            f = f * keep / (1 - prob)
        return net(f, g[k], live[k], ally[k], rel[k])

    weights = np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25], "f")
    pick = tensor(np.eye(11, dtype="f")[:, :10])
    diagonal = tensor(np.eye(10, dtype=bool))
    weight = tensor(np.r_[weights, np.full(12, 0 if key in ("noaux", "blank") else 0.35, "f")])
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value, first, later, pred = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        targets = role * weight
        cost = (targets.sum(-1) * live[k]).sum(2) / 8
        aux = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        which = branch[k]
        chosen = pick[which]
        ll = -first.gather(-1, which[..., None]).squeeze(-1)
        risk = (later * chosen[..., None]).sum(2)
        log = F.binary_cross_entropy_with_logits(risk, y[k][..., 2], reduction="none")
        follow = (log * live[k] * (1 - chosen)).sum(2) * (which != 10)
        forecast = later.sigmoid().masked_fill(diagonal, 1.0)
        risk = (forecast * first[..., :10, None].exp()).sum(2) * live[k]
        obs = y[k][..., 2]
        marginal = F.binary_cross_entropy(risk.clamp(1e-7, 1 - 1e-7), obs, reduction="none").sum(2)
        diff = (risk - obs) * live[k]
        a = (diff * ally[k]).sum(2)
        b = (diff * ~ally[k]).sum(2)
        number = (a.square() + b.square()) / 2
        wm = dict(pool=0, sum=0, dual=1, balanced=0.5, soft=0.25).get(key, 1.0)
        wc = dict(sum=1, dual=1, balanced=0.5).get(key, 0.0)
        loss = (ll + follow + 0.9 * cost * (key != "norole") + wm * marginal + wc * number) * (
            key != "direct"
        ) + 0.35 * aux
        duel = F.binary_cross_entropy_with_logits(pred, edge_y[k], reduction="none")
        loss = loss + (duel * valid[k][..., None]).sum((2, 3, 4)) * 0.16 * (key != "nofuture")
        loss.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value, first, later, pred = forward(k)
            conditional = later.sigmoid() * live[k].unsqueeze(2)
            conditional = conditional.masked_fill(diagonal, 1.0)
            preds.append(
                torch.cat(
                    [
                        first.exp(),
                        conditional.flatten(2),
                        value.sigmoid()[..., None],
                        score.sigmoid().flatten(2),
                        (pred.sigmoid() * valid[k][..., None]).flatten(2),
                    ],
                    -1,
                )
            )
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = transfer(load())
    m = z["age"] == 32
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x = tensor(features(z, key))
            rel = pair(z, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
