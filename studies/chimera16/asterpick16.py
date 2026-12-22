"""Aster. Competing collectors and short-term survival at impact.

Forecast each T's pickup in ticks +1..63 or +64..320 and survival to
pickup +128 or round end, plus null. For clocks with a carrier require a
fatal drop within two seconds first. Chain conditions on this transition
and then forecasts survival given collector and time. Flat estimates all
twenty outcomes and null directly with the same fatal drop supervision.
Compare strict summed Brier on the 3019 unheld clocks with release data.
Additional controls are exploratory. No later observations enter inputs.
Models share weights across teammates, without player identity.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from asterbank16 import BANK, FILE, OUT, development
from estuarynet16 import DEVICE, SEEDS, tensor
from gapfresh16 import rotate
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F
from viburnumstart16 import SPLITS, splits

MAIN = ("chain", "flat", "still")
TEST = ("ungated", "origin", "direct", "nosound", "wrong", "old", "team", "noeye", "solo", "peer")


def path(s, key):
    return OUT / f"asterpick-{s}-{key}-local.npz"


def data():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    for key in ("r", "e"):
        np.testing.assert_array_equal(t[key], b[key])
    return t, b


def features(t, b, key):
    row = np.arange(len(b["r"]))[:, None]
    order = t["order"]
    live = t["live"][row, order]
    x = t["pos"][row, order, :4]
    base = x[:, :, 3]
    y = base[:, :, :3]
    old = x[:, :, 1, :3]
    m = int(key != "origin")
    delta = b["target"][:, m, None] - y
    gap = np.linalg.norm(delta, axis=-1)
    before = np.linalg.norm(b["target"][:, m, None] - old, axis=-1)
    route, last, wall, line = b["reach"][:, m].transpose(2, 0, 1)
    if key == "direct":
        route, last, wall, line = gap, before, 0 * gap, 0 * gap
    if key == "noeye":
        wall, line = wall * 0, line * 0
    yaw = np.deg2rad(base[..., 3])
    face = (np.cos(yaw) * delta[..., 0] + np.sin(yaw) * delta[..., 1]) / gap.clip(1)
    close = (before - gap).clip(-75, 75) / 60
    progress = (last - route).clip(-100, 100) / 75
    future = np.linalg.norm(delta - 2 * (y - old), axis=-1)
    velocity = np.stack(
        [
            close,
            progress,
            close * np.exp(-gap / 500),
            np.exp(-future / 280),
            np.linalg.norm(y - old, axis=-1) / 60,
            face,
            face * np.exp(-gap / 500),
            line * face,
        ],
        -1,
    )
    if key == "still":
        velocity.fill(0)
    area = np.stack(
        [
            np.log1p(gap / 100),
            np.exp(-gap / 500),
            np.exp(-gap / 110),
            np.exp(-route / 650),
            np.exp(-route / 220),
            np.tanh((route - gap) / 500),
            np.abs(delta[..., 2]) / 120,
            wall,
            line,
        ],
        -1,
    )
    peer = rotate(live)
    if key == "peer":
        area, velocity = area[row, peer], velocity[row, peer]
    sig = t["signal"][row, order, :4].copy()
    if key == "nosound":
        sig[..., 4:] = 0
    if key == "wrong":
        sig[..., 4:] = sig[row, peer, ..., 4:]
    if key == "team":
        common = sig[..., 4:].reshape(len(x), 2, 5, 4, 2) * live.reshape(len(x), 2, 5, 1, 1)
        sig[..., 4:] = common.max(2).repeat(5, 1)
    if key == "old":
        sig = np.concatenate([np.zeros_like(sig[:, :, :2]), sig[:, :, :2]], 2)
    eye = t["geom"][:, 3][row, order]
    enemy = (np.arange(10)[:, None] // 5 != np.arange(10) // 5)[None, ..., None]
    out = eye[row[:, :, None], np.arange(10)[None, :, None], order[:, None, :]]
    gaze = np.concatenate([(out * enemy).max(2), (out * enemy).max(1)], -1)
    if key == "noeye":
        gaze.fill(0)
    hand = (np.arange(10) == b["holder"][:, None]) & b["held"][:, None]
    equipment = base[..., 5:9] / [100, 100, 5000, 30]
    own = np.concatenate(
        [
            area,
            velocity,
            hand[..., None],
            equipment,
            (base[..., 14:15] > 0),
            t["roles"][row, order],
            sig.reshape(len(x), 10, -1),
            gaze,
        ],
        -1,
    )
    h = b["record"]
    count = live.reshape(len(x), 2, 5).sum(-1)
    info = np.c_[b["held"], np.log1p(h[:, 1]), h[:, 2:4], count, t["context"][:, 1], t["j"] < 5]
    if key == "solo":
        own[:, 5:] = 0
    return tensor(own.astype("f")), tensor(info.astype("f")), tensor(live), tensor(hand)


def labels(t, b):
    who = b["who"]
    clock = who * 2 + (b["acquire"] >= 64)
    mark = np.where(who < 5, clock * 2 + b["safe"], 20)
    death = t["dt"][np.arange(len(who))[:, None], t["order"]] <= 128
    return mark, np.c_[mark, b["release"] <= 128, b["held"], b["active"], death].astype(np.int64)


class Collect(nn.Module):
    def __init__(self, n, a, c, key):
        super().__init__()
        self.key = key

        def w(i, j, g=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (g / i**0.5))

        self.input = w(a, 24)
        self.bias = nn.Parameter(torch.zeros(n, 1, 24, device=DEVICE))
        self.cast = w(48 + c, 24, 0.65)
        self.selfmap = w(24, 24, 0.75)
        self.head = w(24, 6, 0.32)
        self.event = w(24, 1, 0.35)

    def forward(self, x, z, live, hand):
        n, m = x.shape[:2]
        h = F.silu(x.flatten(1, 2) @ self.input + self.bias)
        h = F.dropout(h, 0.12, self.training).reshape(n, m, 10, 24)
        teammates = h.masked_fill(~live[..., None], -1.0e3).view(n, m, 2, 5, 24).amax(3)
        summary = torch.cat([teammates.flatten(-2), z], -1) @ self.cast
        unit = F.silu((h.flatten(1, 2) @ self.selfmap).view_as(h) + summary.unsqueeze(-2))
        holder = (hand[..., None] * unit).sum(2)
        drop = (holder @ self.event).squeeze(-1) - 1.9
        heads = (unit.flatten(1, 2) @ self.head).view(n, m, 10, 6)
        scores = heads[:, :, :5, :4].masked_fill((~live[:, :, :5] | hand[:, :, :5])[..., None], -1.0e4)
        if self.key == "flat":
            law = F.pad(scores.flatten(-2) - 4.35, (0, 1)).log_softmax(-1)
        else:
            hazard = F.pad(scores[..., :2].flatten(-2) - 3.35, (0, 1)).log_softmax(-1)
            survive = scores[..., 2:].flatten(-2) + 1.65
            both = torch.stack([F.logsigmoid(-survive), F.logsigmoid(survive)], -1)
            law = torch.cat([(hazard[..., :10, None] + both).flatten(-2), hazard[..., 10:]], -1)
        return law, drop, heads[..., 4] - 2.2

    def loss(self, out, y, live):
        law, drop, risk = out
        loss = -law.gather(-1, y[..., :1]).squeeze(-1)
        if self.key not in ("flat", "ungated"):
            loss = loss * y[..., 1]
        fatal = F.binary_cross_entropy_with_logits(drop, y[..., 1].float(), reduction="none") * y[..., 2]
        harm = F.binary_cross_entropy_with_logits(risk, y[..., 4:].float(), reduction="none")
        return (loss + 0.5 * fatal + 0.10 * (live * harm).sum(2)).mean(1).sum()

    def predict(self, out, held):
        law, drop, risk = out
        p = law.exp()[..., :20]
        gate = torch.where(held, drop.sigmoid(), 1.0)
        if self.key not in ("flat", "ungated"):
            p = p * gate[..., None]
        return torch.cat([p, 1 - p.sum(-1, keepdim=True), gate[..., None], risk.sigmoid()], -1)


def fit(args, y, split, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, z, live, hand = args
    tr, te = split
    n = len(tr)
    model = Collect(n, x.shape[-1], z.shape[-1], key)
    w = tensor(tr.astype("f"))
    mu, inv = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    a, b = standard(z, w)

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * inv[:, :, None]).clamp(-5, 5), ((z[k] - a) * b).clamp(-5, 5), live[k], hand[k]
        )

    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.23, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(v), (154, 80)) for v in tr]))
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), y[k], live[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        size = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(v), size) for v in te]))
        keep = tensor(np.arange(size)[None] < te.sum(1)[:, None])
        p = torch.cat([model.predict(run(k), hand[k].any(-1)) for k in ix.split(160, 1)], 1)
        return p[keep][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, b = data()
    y = tensor(labels(t, b)[1])
    d = development()[0]
    for s in (*SPLITS, "clean"):
        tr, te = splits(d, t, s)
        tr = tr & b["active"]
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = features(t, b, key)
            p = torch.stack([fit(args, y, (tr, te), key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -2.0e-6 and p.max() <= 1.000002
            np.testing.assert_allclose(p[:, :21].sum(1), 1, atol=2.0e-6)
            invalid = (~args[2] | args[3])[:, :5].cpu().numpy()
            assert not p[:, :20].reshape(-1, 5, 4)[invalid].any()
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
