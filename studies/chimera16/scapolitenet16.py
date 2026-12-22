"""Scapolite. Predict a specific third player after the opening exchange.

Each potential first death has a distribution over killers. Given
each opposing gun killer, compete four teammates of the casualty
with no gun reply. Train the reply likelihood on observed branches
only. At evaluation sum all 50 possible first gun pairs. Death by
other means, ties between killer and victim deaths and no first
casualty contribute no trade. Keep the two-second horizon throughout.
The trade clock begins strictly after the first death. Spectator only.
"""

import time

import numpy as np
import torch
from anorthitechain16 import BATCH, STEPS, cause
from anorthitechain16 import Net as Parent
from anorthitenet16 import CACHE, SEEDS, SPLITS, features, load, pair, targets, tensor, transfer
from axinitepair16 import J
from torch.nn import functional as F

MAIN = ("coupled", "kill", "plain", "rival")
TEST = ("trade", "damage", "noloss", "solo", "motion", "silent", "wrong", "lagged")


def path(s, k):
    return CACHE / f"scapolitenet-{s}-{k}-local.npz"


def response(z):
    first = targets(z)
    k = cause(z)
    j = J[first.clip(0, 9), k.clip(0, 4)]
    clock = z["ten_death"].min(1)
    hit = z["frag"][np.arange(len(k)), :, j % 5]
    valid = (first[:, None] // 5 == np.arange(10) // 5) & (k[:, None] != 5)
    reply = valid & (hit > clock[:, None]) & (hit <= 128)
    assert reply.sum(1).max() <= 1
    return np.where(reply.any(1), reply.argmax(1) % 5, 5)


class Net(Parent):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.response = torch.nn.Parameter(torch.zeros(n, 1, 1, 1, 1, 1, 4, device=self.final.device))
        self.diag = tensor(np.eye(5, dtype=bool)).reshape(1, 1, 1, 5, 1, 5)

    def forward(self, x, graph, live, ally, rel):
        scores, value, first, later, pred, choice = super().forward(x, graph, live, ally, rel)
        n, m = x.shape[:2]
        # side of victim, victim, killer, potential responder
        w = self.response.unbind(-1)
        c = dict(trade=4, damage=1).get(self.key, 2)
        rank = pred[..., c].reshape(n, m, 2, 5, 5).transpose(-1, -2).unsqueeze(3)
        p = later.view(n, m, 2, 5, 2, 5)
        risk = torch.stack([p[:, :, 0, :, 1], p[:, :, 1, :, 0]], 2).unsqueeze(-1)
        adj = graph[:, :, :10].reshape(n, m, 2, 5, 2, 5)
        friend = torch.stack([adj[:, :, 0, :, 0], adj[:, :, 1, :, 1]], 2).unsqueeze(4)
        live_reply = live.view(n, m, 2, 1, 1, 5) & ~self.diag
        base = rank * (1 + w[0]) + 4 * w[1] + 2 * (c == 4)
        coupled = self.key not in ("kill", "plain")
        raw = base + coupled * ((0.35 + w[2]) * (risk + 2.5) + 3 * w[3] * friend)
        a = raw.expand(n, m, 2, 5, 5, 5).masked_fill(~live_reply, -1.0e4)
        out = F.pad(a, (0, 1)).log_softmax(-1).view(n, m, 10, 5, 6)
        return scores, value, first, later, pred, choice, out


def fit(x, rel, valid, edge_y, g, live, ally, y, win, branch, killer, reply, split, key, seed):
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
        score, value, first, later, pred, choice, out = forward(k)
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
        selected = (choice * chosen[..., None]).sum(2)
        actor = -selected.gather(-1, killer[k][..., None]).squeeze(-1)
        loss = loss + 0.65 * actor
        assigned = (out * chosen[..., None, None]).sum(2)
        who = killer[k]
        active = assigned.gather(2, who.clamp_max(4)[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        retribution = -active.gather(-1, reply[k][..., None]).squeeze(-1)
        loss = loss + 0.85 * retribution * (who != 5) * (key != "plain")
        loss.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value, first, later, pred, choice, out = forward(k)
            conditional = later.sigmoid() * live[k].unsqueeze(2)
            conditional = conditional.masked_fill(diagonal, 1.0)
            prob = first.exp()[..., :10, None, None] * choice.exp()[..., :5, None] * out.exp()[..., :5]
            trade = prob.view(n, k.shape[1], 2, 5, 5, 5).sum((3, 4)).flatten(2)
            preds.append(
                torch.cat(
                    [
                        first.exp(),
                        conditional.flatten(2),
                        value.sigmoid()[..., None],
                        score.sigmoid().flatten(2),
                        choice.exp().flatten(2),
                        trade,
                        prob.flatten(2),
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
        tensor(cause(z)),
        tensor(response(z)),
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
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 672)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
