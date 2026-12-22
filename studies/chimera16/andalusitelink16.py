"""Andalusite. Require that any return kill is a loss to its target.

Given each possible first victim and shooter, factor the probability of
each reply into the later death of the shooter and a competing-risks
distribution over teammates conditional on this death. Reuse the
casualty logits under the assumption that knowing the shooter adds
no further information given the first victim. A bias of four log
units towards a gun reply after the shooter dies is a prior, checked
against two. Backpropagate the marginal reply likelihood, leaving
the other losses, through-pause inputs and training folds unchanged.
Development spectator estimates only.
"""

import time

import numpy as np
import torch
from andalusitenet16 import CACHE, SEEDS, SPLITS, bank, cause, load, prepared, response, save, targets, tensor
from scapolitenet16 import BATCH, STEPS
from scapolitenet16 import Net as Prior
from torch.nn import functional as F

MAIN = ("linked",)
TEST = ("soft",)


def path(s, k):
    return CACHE / f"andalusitelink-{s}-{k}-local.npz"


class Net(Prior):
    def forward(self, x, graph, live, ally, rel):
        scores, value, first, later, pred, choice, out = super().forward(x, graph, live, ally, rel)
        n, m = x.shape[:2]
        hazard = later.view(n, m, 2, 5, 2, 5)
        hazard = torch.stack([hazard[:, :, 0, :, 1], hazard[:, :, 1, :, 0]], 2).reshape(n, m, 10, 5, 1)
        bonus = 2 if self.key == "soft" else 4
        rank = out[..., :5] - out[..., 5:] + bonus
        cond = F.pad(rank, (0, 1)).log_softmax(-1)
        reply = F.logsigmoid(hazard) + cond[..., :5]
        no = torch.logaddexp(F.logsigmoid(-hazard), F.logsigmoid(hazard) + cond[..., 5:])
        return scores, value, first, later, pred, choice, torch.cat([reply, no], -1)


def fit(x, rel, valid, edge_y, g, live, ally, y, win, branch, killer, reply, split, key, seed, adjust=None):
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
        outputs = net(f, g[k], live[k], ally[k], rel[k])
        return outputs if adjust is None else adjust(k, *outputs)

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
    z = bank()
    if "frag" not in z:
        z["frag"] = load()["frag"]
    m = np.ones(len(z["r"]), dtype=bool)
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
            x, rel = prepared(z, "fresh")
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 672)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p)
            with np.load(path(s, key)) as f:
                assert (f["triple"].sum(3) <= f["loss"] + 1.0e-6).all()
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
