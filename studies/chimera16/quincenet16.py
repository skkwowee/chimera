"""Quince. Who exchanges gun damage with each player after a quiet second?

Primary fixed before fitting. Strict summed Brier for 11 possible
outcomes, first dealing or taking opposing gun HP with one of five
opponents after a quiet second through +5s, or no such exchange.
Average within clock among living players. Compare a gate and two
successive competing risks with a direct 11-way prediction on the
same representation. All windows stay anchored to the forecast.
For each possible exchange, predict the return hit and six endings.
At inference marginalize over unobserved exchanges and directions.

A two-stage graph encodes each pair then pools the most salient
features over live opponents for each player. Update each edge with
both players' summaries. Direct-only training retains direct binary
tasks. Detached suppresses the other player's summary. Solo removes
team sums. No_pair drops path features only at the last edge update.
No_angle omits Umber and Vale. Apart moves each opener's potential
angles to different live opponents. Other controls follow Pecan.
Development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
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
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("full", "pure")
TEST = (
    "detached",
    "no_pair",
    "no_angle",
    "apart",
    "solo",
    "wrong",
    "team",
    "silent",
    "gun",
    "step",
    "old",
    "static",
    "reverse",
)
STEPS = 130
BATCH = 40

ROUTES = ("flat", "zero")
EXTRA = ("heading", "back", "unfiltered", "switch", "alone", "nearby", "suppressed")
WIDE = ROUTES + EXTRA


def append(t, e, key):
    """Follow-up. Matched 144-column control with zero extra path
    weights. Flat uses uniform directions, switch reassigns the entire
    block to other living opponents. Alone retains only one mover at
    a time. Nearby duplicates the one-second block at two seconds.
    Suppressed removes the listener flags from the wider model.
    """
    with np.load(OUT / "quincepath-local.npz") as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        extra = f[key if key in ("heading", "back", "unfiltered") else "flat"]
    if key == "zero":
        extra[:] = 0
    if key == "alone":
        extra.reshape(len(extra), 50, 2, 8)[..., [0, 1, 4, 5, 6, 7]] = 0
    if key == "switch":
        extra = extra[np.arange(len(extra))[:, None], 5 * V + t["peer"][:, K] % 5]
    if key == "nearby":
        extra[..., 8:] = extra[..., :8]
    return torch.cat([e, tensor(extra)], -1)


def path(s, key):
    return OUT / f"quincenet-{s}-{key}-local.npz"


class Player(nn.Module):
    def __init__(self, n, key):
        super().__init__()

        def w(i, j, s=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * s / i**0.5)

        self.key = key
        self.edge = w(144 if key in WIDE else 128, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.actor = w(120, 48)
        self.local = w(48, 48)
        self.team = w(48, 48, 0.3)
        self.readout = w(48, 16, 0.35)
        self.start = w(48, 32, 0.6)
        self.finish = w(48, 32, 0.6)
        self.match = w(32, 32)
        self.duel = w(32, 24, 0.4)
        self.base = nn.Parameter(
            tensor(
                [0.0, -3.4, -3.7, -4.7, -7.0, -3.5, -2.6, -3.4, -5.0, -3.5, -3.8, -3.0, 0.0, -2.5, -3.5, -5.0]
            ).repeat(n, 1, 1)
        )
        self.prior = nn.Parameter(
            tensor(
                [-5.4, -5.4, -5.4, -5.4, -4.8, -4.8]
                + [0.0, -0.5, 1.0, -2.0, -2.0, -1.0, 0.0, 1.0, -0.5, -2.0, -1.0, -2.0]
                + [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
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
        v = (pair @ self.duel + self.prior).view(n, m, 10, 5, 24)
        logits = v[..., :6].masked_fill(~opp[..., None], -1.0e4).transpose(-1, -2).reshape(n, m, 10, 3, 10)
        return head, F.pad(logits, (0, 1)), v

    def loss(self, out, live, opp, y, aux):
        head, logits, v = out
        phase, choice, delay, end, reply = y.unbind(-1)
        event = choice < 10
        early = event & (delay <= 160)
        quiet = phase == 0

        def ce(p, k):
            return -p.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        label = torch.stack([torch.where(early, choice, 10), choice, choice], -1)
        t1, t2, direct = ce(logits, label).unbind(-1)
        part = ce(head[..., :4], phase) + quiet * (t1 + (~early) * t2)
        by = v.gather(-2, (choice % 5)[..., None, None].expand(*choice.shape, 1, 24)).squeeze(-2)
        side = (choice // 5).clamp(max=1)
        fate = (
            by[..., 6:18].unflatten(-1, (2, 6)).gather(-2, side[..., None, None].expand(*side.shape, 1, 6)).squeeze(-2)
        )
        ret = by[..., 18:20].gather(-1, side[..., None]).squeeze(-1)
        after = ce(fate, end) + 0.65 * F.softplus((1 - 2 * reply) * ret)
        raw = F.softplus((1 - 2 * aux) * head[..., 4:])
        loss = direct + 0.45 * raw[..., 1:].sum(-1)
        if self.key != "pure":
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
        return (
            torch.cat([gate, first, last, direct[..., :10], ends, answer, head[..., 4:].sigmoid()], -1)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", action="store_true")
    wider = parser.parse_args().paths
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
    y = np.stack([u[k] for k in ("phase", "contact", "delay", "end", "answer")], -1)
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
        base, ctrl = (ROUTES, EXTRA) if wider else (MAIN, TEST)
        for key in base + (ctrl if s == "strict" else ()):
            ts = time.monotonic()
            x, e = inputs(t, g, h, b, "silent" if key == "suppressed" else "full" if wider else key)
            if wider:
                e = append(t, e, key)
            p = torch.stack([fit(x, e, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            mass = p[..., 4:24].sum(2)
            np.testing.assert_allclose(p[..., :4].sum(2), t["live"], atol=2e-6)
            np.testing.assert_allclose(p[..., 34:46].sum(2), mass, atol=2e-6)
            assert (p[..., 46:56] <= p[..., 4:14] + p[..., 14:24] + 1.0e-6).all()
            assert (mass <= p[..., 0] + 1.0e-6).all()
            assert not p[~t["live"]].any()
            assert not p[..., 4:34].reshape(*valid.shape[:2], 6, 5).transpose(0, 1, 3, 2)[~valid].any()
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
