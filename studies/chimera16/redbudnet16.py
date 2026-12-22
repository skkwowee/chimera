"""Redbud. Which engagements end in an immediate trade?

Primary fixed before training. Strict all-clock living-player Brier for
a paired trade after a quiet second and an exchange. Compare Full with
No_help in the same two-stage Quince encoder with new branching outcomes.
Contact, order, timing and survival follow Quince. Conditional on the
named exchange and its direction, first estimate which member of that
pair dies first or neither by five seconds (ties to focal). Given each
first death, predict a trade, another joint death, or survival of the
other player. Integrate over opponent, direction, order and timing
without giving future events to any input. Also train a parallel six-way
end predictor within exchange and direct binary predictions.

Speaker identity is never fed with the pulse channels. Full keeps the
Iroko channels and adds anonymous reported-radius pulses and interaction
with motion. Peer and Team alter that added block, Prior delays it one
second. Silent removes both Iroko listener channels as well. Heading blanks
the new helper and listener features. Heading and Flat use unchanged
Quince path inputs with the new heads. Development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK, K, V
from kauribank16 import FILE as KAURI
from nyssabank16 import FILE as NYSSA
from pecanbank16 import FILE as PECAN
from pecannet16 import inputs
from quincebank16 import FILE as QUINCE
from quincenet16 import append
from redbudpath16 import FILE as COVER
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("full", "no_help", "heading", "flat")
TEST = ("other", "lag", "switch", "no_step", "peer", "team", "prior", "silent", "no_move", "solo", "reverse")
STEPS = 130
BATCH = 40


def path(s, key):
    return OUT / f"redbudnet-{s}-{key}-local.npz"


def blocks(t, g, h, b, z, key):
    x, e = inputs(t, g, h, b, {"silent": "silent", "no_move": "static", "reverse": "reverse"}.get(key, "full"))
    e = append(t, e, "flat" if key == "flat" else "heading")
    cover = z[key if key in ("lag", "other") else "cover"]
    i = np.arange(len(x))[:, None]
    if key == "switch":
        cover = cover[i, 5 * V + t["peer"][:, K] % 5]
    if key in ("heading", "flat", "no_help"):
        cover = cover * 0
    flags = z["step"].astype("f")
    flags = flags[:, :, 2:] if key == "prior" else flags[:, :, :2]
    if key == "peer":
        flags = flags[i, t["peer"]]
    if key == "team":
        count = t["live"].reshape(-1, 2, 5).sum(2).clip(min=1)
        group = flags.reshape(len(x), 2, 5, 2, 4).sum(2) / count[:, :, None, None]
        flags = group.repeat(5, axis=1)
    pulse = flags[:, :, 1].max(2, keepdims=True)
    step = np.concatenate([flags.reshape(len(x), 10, 8), pulse * t["move"], pulse * t["earlier"]], -1).astype("f")
    if key in ("heading", "flat", "silent", "no_step"):
        step[:] = 0
    if key == "no_move":
        step[..., 8:] = 0
    return torch.cat([x, tensor(step)], 2), torch.cat([e, tensor(cover)], 2)


def order(u):
    q = u["contact"]
    lag = u["lag"]
    foe = (1 - np.arange(10) // 5) * 5 + q % 5
    other = np.take_along_axis(lag, foe, axis=1)
    event = q < 10
    who = np.where(event & (np.minimum(lag, other) < 999), 1 + (lag > other), 0)
    second = np.where(event & (np.maximum(lag, other) < 999), 1 + (u["end"] >= 4), 0)
    rebuild = np.where(second == 0, who, np.where(second == 1, 3, 3 + who))
    np.testing.assert_array_equal(rebuild, u["end"])
    return who, second


class Player(nn.Module):
    def __init__(self, n, key):
        super().__init__()

        def w(i, j, s=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * s / i**0.5)

        self.key = key
        self.edge = w(160, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.actor = w(136, 48)
        self.local = w(48, 48)
        self.team = w(48, 48, 0.3)
        self.readout = w(48, 16, 0.35)
        self.start = w(48, 32, 0.6)
        self.finish = w(48, 32, 0.6)
        self.match = w(32, 32)
        self.duel = w(32, 32, 0.4)
        self.base = nn.Parameter(
            tensor(
                [0.0, -3.4, -3.7, -4.7, -7.0, -3.5, -2.6, -3.4, -5.0, -3.5, -3.8, -3.0, 0.0, -2.5, -3.5, -5.0]
            ).repeat(n, 1, 1)
        )
        self.prior = nn.Parameter(
            tensor(
                [-5.4, -5.4, -5.4, -5.4, -4.8, -4.8]
                + [0.0, -0.5, 1.0, -2.0, -2.0, -1.0, 0.0, 1.0, -0.5, -2.0, -1.0, -2.0]
                + [0.0, 0.0]
                + [-0.3, 1.0, -3.0, -2.0, -3.0, -2.0, 1.0, -0.3, -3.0, -2.0, -3.0, -2.0]
            ).repeat(n, 1, 1)
        )

    def forward(self, x, e, live, opp):
        n, m = x.shape[:2]
        u = F.silu(e.flatten(1, 2) @ self.edge + self.bias)
        message = u.view(n, m, 10, 5, 32).masked_fill(~opp[..., None], -1.0e4).amax(3) * live[..., None]
        a = F.dropout(
            F.silu(torch.cat([x, message], -1).flatten(1, 2) @ self.actor), 0.18, self.training
        ) * live.reshape(n, m * 10, 1)
        team = (a.view(n, m * 2, 5, 48).sum(2) @ self.team).repeat_interleave(5, 1)
        h = F.silu(a @ self.local + team * (self.key != "solo"))
        head = (h @ self.readout + self.base).view(n, m, 10, 16)
        left = (h @ self.start).view(n, m, 2, 5, 1, 32)
        right = (h @ self.finish).view(n, m, 2, 1, 5, 32).flip(2)
        pair = (left + right * (self.key != "detached")).reshape(n, m * 50, 32)
        pair = F.silu(pair + (u @ self.match) * (self.key != "no_pair"))
        v = (pair @ self.duel + self.prior).view(n, m, 10, 5, 32)
        logits = v[..., :6].masked_fill(~opp[..., None], -1.0e4).transpose(-1, -2).reshape(n, m, 10, 3, 10)
        return head, F.pad(logits, (0, 1)), v

    def loss(self, out, live, opp, y, aux):
        head, logits, v = out
        phase, choice, delay, end, reply, who, second = y.unbind(-1)
        event = choice < 10
        early = event & (delay <= 160)
        quiet = phase == 0

        def ce(p, k):
            return -p.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        label = torch.stack([torch.where(early, choice, 10), choice, choice], -1)
        t1, t2, direct = ce(logits, label).unbind(-1)
        part = ce(head[..., :4], phase) + quiet * (t1 + (~early) * t2)
        by = v.gather(-2, (choice % 5)[..., None, None].expand(*choice.shape, 1, 32)).squeeze(-2)
        side = (choice // 5).clamp(max=1)
        fate = (
            by[..., 6:18].unflatten(-1, (2, 6)).gather(-2, side[..., None, None].expand(*side.shape, 1, 6)).squeeze(-2)
        )
        ret = by[..., 18:20].gather(-1, side[..., None]).squeeze(-1)
        after = ce(fate, end) + 0.65 * F.softplus((1 - 2 * reply) * ret)

        chain = (
            by[..., 20:].unflatten(-1, (2, 6)).gather(-2, side[..., None, None].expand(*side.shape, 1, 6)).squeeze(-2)
        )
        which = ce(F.pad(chain[..., :2], (1, 0)), who)
        next_stage = chain[..., 2:].unflatten(-1, (2, 2))
        leaf = next_stage.gather(-2, (who - 1).clamp(min=0)[..., None, None].expand(*side.shape, 1, 2)).squeeze(-2)
        after = after + which + (who > 0) * ce(F.pad(leaf, (1, 0)), second)
        raw = F.softplus((1 - 2 * aux) * head[..., 4:])
        loss = direct + 0.45 * raw[..., 1:].sum(-1)
        loss = loss + part + event * after + raw[..., 0] * (quiet & ~event)
        return ((loss * live).sum(-1) / live.sum(-1)).mean(1).sum()

    def predict(self, out, live, opp):
        head, logits, v = out
        a, b, direct = logits.softmax(-1).unbind(-2)
        gate = head[..., :4].softmax(-1)
        first = gate[..., :1] * a[..., :10]
        last = gate[..., :1] * a[..., 10:] * b[..., :10]
        prob = first + last
        fate = v[..., 6:18].unflatten(-1, (2, 6)).softmax(-1).transpose(-3, -2)
        ends = (prob.unflatten(-1, (2, 5))[..., None] * fate).sum(-2).flatten(-2)
        answer = prob * v[..., 18:20].sigmoid().transpose(-2, -1).flatten(-2)

        chain = v[..., 20:].unflatten(-1, (2, 6)).transpose(-3, -2)
        root = F.pad(chain[..., :2], (1, 0)).softmax(-1)
        branch = F.pad(chain[..., 2:].unflatten(-1, (2, 2)), (1, 0)).softmax(-1)
        first_dead = root[..., 1:, None] * branch
        result = torch.cat(
            [root[..., :1], first_dead[..., 0], first_dead[..., 1].sum(-1, keepdim=True), first_dead[..., 2]], -1
        )
        full = prob.unflatten(-1, (2, 5))[..., None]
        return (
            torch.cat(
                [
                    gate,
                    first,
                    last,
                    direct[..., :10],
                    ends,
                    answer,
                    head[..., 4:].sigmoid(),
                    (full * result).flatten(-3),
                    (full * fate).flatten(-3),
                ],
                -1,
            )
            * live[..., None]
        )


def fit(x, e, live, opp, y, aux, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * opp.flatten(1)).flatten(1))
    model = Player(len(tr), key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4),
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4),
            live[k],
            opp[k],
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), live[k], opp[k], y[k], aux[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = [model.predict(run(k), live[k], opp[k]) for k in idx.split(48, 1)]
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(KAURI) as f:
        g = dict(f)

    with np.load(NYSSA) as f:
        h = dict(f)
    with np.load(PECAN) as f:
        b = dict(f)
    for v in (g, h, b):
        np.testing.assert_array_equal(t["r"], v["r"])
    d = development()[0]
    valid = (t["live"][:, V] & t["live"][:, K]).reshape(-1, 10, 5)

    with np.load(QUINCE) as f:
        u = dict(f)
    np.testing.assert_array_equal(t["r"], u["r"])
    with np.load(COVER) as f:
        z = dict(f)
    np.testing.assert_array_equal(t["r"], z["r"])
    y = np.stack([u[k] for k in ("phase", "contact", "delay", "end", "answer")] + list(order(u)), -1)
    clean = u["clean"]
    active = u["contact"] < 10
    targets = t["targets"]
    aux = np.stack(
        [
            clean,
            clean,
            active,
            u["answer"],
            u["end"] >= 4,
            (u["contact"] < 5) & ~clean,
            (u["contact"] >= 5) & active & clean,
            u["lag"] < 999,
            np.where(np.arange(10) < 5, t["won"][:, None], 1 - t["won"][:, None]),
            u["shot"] <= 128,
            targets[..., 4],
            targets[..., 7],
        ],
        -1,
    )
    args = (tensor(t["live"]), tensor(valid), tensor(y), tensor(aux.astype("f")))
    for s in SPLITS:
        split = folds(d, t["r"], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, e = blocks(t, g, h, b, z, key)
            p = torch.stack([fit(x, e, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            mass = p[..., 4:24].sum(2)
            np.testing.assert_allclose(p[..., :4].sum(2), t["live"], atol=2e-6)
            np.testing.assert_allclose(p[..., 34:46].sum(2), mass, atol=2e-6)
            assert (p[..., 46:56] <= p[..., 4:14] + p[..., 14:24] + 1.0e-6).all()
            assert (mass <= p[..., 0] + 1.0e-6).all()
            assert not p[~t["live"]].any()
            assert not p[..., 4:34].reshape(*valid.shape[:2], 6, 5).transpose(0, 1, 3, 2)[~valid].any()
            for lo in (68, 128):
                joint = p[..., lo : lo + 60].reshape(*clean.shape, 10, 6)
                np.testing.assert_allclose(joint.sum(-1), p[..., 4:14] + p[..., 14:24], atol=1.0e-6)
                if lo == 128:
                    np.testing.assert_allclose(
                        joint.reshape(*clean.shape, 2, 5, 6).sum(3).reshape(*clean.shape, 12),
                        p[..., 34:46],
                        atol=1.0e-6,
                    )
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
