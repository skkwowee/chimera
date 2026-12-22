"""Peridot. Predict every live friendly player's next exchange after a wound.

At +38, marginalize 4 shot windows, 4 damage states and 3 survival
states, including a surviving trade. These windows overlap. 'Hit'
includes repeat fire on the original shooter or their gun death.
The labels use attacker identity, never supplied at inference. All
fits share public counts. Frozen and early hold friendly data at
the wound and +16 while retaining current risk set and public score.
Model has no access to the other team's poses or inventory.
"""

import time

import numpy as np
import torch
from garnetnet16 import DEVICE, SEEDS, SPLITS, tensor
from labradoritecue16 import A, cosine, sine, wrap
from peridotbank16 import OUT, load
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "direct", "peer", "old", "blind", "independent")
TEST = (
    "nostep",
    "nogun",
    "early",
    "frozen",
    "quiet",
    "noscreen",
    "nohist",
    "solo",
    "body",
    "flip",
    "winner",
    "broad",
    "unmasked",
    "onlystart",
    "late",
)


def path(s, k):
    return OUT / f"peridotgear-{s}-{k}-local.npz"


def actors(z, key):
    age = 0 if key == "frozen" else 16 if key == "early" else 38
    x = z["x"]
    now = x[:, :, age]
    start = x[:, :, 0]
    mid = x[:, :, min(16, age)]
    row = np.arange(len(x))
    v = z["v"] % 5
    last = np.where(x[row, v, : age + 1, 5] > 0, np.arange(age + 1), 0).max(1)
    anchor = x[row, v, last][:, None, :3]
    identity = np.arange(5)[None, :] == v[:, None]

    def pile(*items):
        return np.stack(items, -1)

    def aim(a, b):
        vec = b[:, :, :3] - a[:, :, :3]
        dist = np.linalg.norm(vec, axis=-1)
        theta = np.degrees(np.arctan2(vec[:, :, 1], vec[:, :, 0])) - a[:, :, 3]
        near = np.exp(-dist / 650)
        return pile(
            near, near**2, vec[:, :, 2] / 100, sine(theta), cosine(theta), np.exp(-abs(wrap(theta)) / 25) * near
        )

    counts = z["counts"][:, :, 38]
    meta = np.c_[z["side"], z["clock"] / 60, counts, counts[:, 0] - counts[:, 1], now[row, v, 5] / 100, last / 38]
    frame = np.concatenate(
        [
            pile(
                identity,
                now[:, :, 5] / 100,
                now[:, :, 6] / 100,
                now[:, :, 7] / 4000,
                now[:, :, 8] > 0,
                now[:, :, 9],
                now[:, :, 10],
                now[:, :, 11],
                now[:, :, 14] > 0,
                start[:, :, 5] / 100,
                (start[:, :, 5] - now[:, :, 5]) / 100,
            ),
            np.broadcast_to(meta[:, None], (*identity.shape, meta.shape[1])),
            aim(start, start[row, v, None, :3]),
            aim(now, anchor),
        ],
        2,
    )

    def update(a, b):
        move = b[:, :, :2] - a[:, :, :2]
        speed = np.linalg.norm(move, axis=-1) / 80
        theta = np.degrees(np.arctan2(move[:, :, 1], move[:, :, 0])) - a[:, :, 3]
        diff = wrap(b[:, :, 3] - a[:, :, 3])
        return pile(
            speed,
            sine(theta) * speed,
            cosine(theta) * speed,
            sine(diff),
            abs(diff) / 90,
            (b[:, :, 4] - a[:, :, 4]) / 30,
        )

    move = np.concatenate([update(start, now), update(start, mid), update(x[:, :, max(0, age - 8)], now)], 2)
    view = z["screen"][:, :, : age + 1]
    sight = pile(view[:, :, 0], view[:, :, -1], view.any(2), view.mean(2), view[:, :, -8:].mean(2))
    end = 1 if age == 0 else 3 if age == 16 else 6
    event = z["history"][:, :, :end]
    history = np.concatenate([event[:, :, 0], event[:, :, -1], event.sum(2)], 2)
    sound = z["sound"].copy()
    if key == "peer":
        alive = z["live"]
        d = (np.arange(5)[None, :] - np.arange(5)[:, None] - 1) % 5
        peer = np.where(alive[:, None], d, 10).argmin(2)
        sound = sound[row[:, None], peer]
    if key == "flip":
        mask = np.random.default_rng(16).integers(2, size=(*sound.shape[:2], 1, 1, 1))
        sound = np.where(mask, sound[..., (-np.arange(12)) % 12], sound)
    if key == "late":
        sound[:, :, 0] = 0
    spin = wrap((mid if key == "old" else now)[:, :, 3] - start[:, :, 3])

    def report(group):
        delta = wrap(spin[:, :, None] - A)
        amount = group.any(2)
        best = (np.exp(-abs(delta) / 24) * amount).max(2)
        root = (np.exp(-abs(A) / 24) * amount).max(2)
        return pile(
            group.sum((2, 3)),
            amount.any(2),
            root,
            (sine(A) * amount).sum(2),
            best,
            best - root,
            best * (abs(spin) > 25),
            best * np.exp(-np.linalg.norm(anchor - now[:, :, :3], axis=2) / 650),
        )

    audio = []
    for mode in range(2):
        for b, e in [(0, 1), (1, end), (max(1, end - 2), end)]:
            r = report(sound[:, :, b:e, mode])
            if key == "blind":
                r[:, :, 3:] = 0
            if (key == "onlystart" and b > 0) or (key == "nostep" and mode == 0) or (key == "nogun" and mode == 1):
                r[:] = 0
            if key == "quiet":
                r[:] = 0
            audio.append(r)
    return np.concatenate(
        [frame, move * (key != "body"), sight * (key != "noscreen"), history * (key != "nohist"), *audio], 2
    ).astype("f")


def labels(z):
    shot = z["shot"]
    a = (shot <= 128) * (1 + (shot > 64) + (shot > 96))
    b = (z["given"] <= 128) * 1 + (z["hit"] <= 128) + (z["finish"] <= 128)
    assert np.all((z["finish"] > 128) | (z["hit"] <= 128))
    c = (z["lost"] <= 128) * 1 + z["trade"] * 2
    return (a * 4 + b) * 3 + c


class Net(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.summary = w(64, 24)
        self.out = w(24, 11, 0.3)
        self.win = w(24, 4, 0.25)
        self.bias = nn.Parameter(torch.zeros(n, 1, 11, device=DEVICE))
        self.hit = nn.Parameter(torch.zeros(n, 1, 4, 4, device=DEVICE))
        self.loss = nn.Parameter(torch.zeros(n, 1, 16, 3, device=DEVICE))
        self.prior = tensor(np.log(np.array([0.68, 0.12, 0.12, 0.08, 0.86, 0.07, 0.04, 0.03, 0.84, 0.145, 0.015], "f")))

    def forward(self, x, live):
        n, m = x.shape[:2]

        def pool(v):
            return (v * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 5, 32)
        ctx = pool(a).unsqueeze(2).expand_as(a)
        h = F.silu(torch.cat([a, ctx * (self.key != "solo")], 3).flatten(1, 2) @ self.summary)
        win = pool(h.view(n, m, 5, 24)) @ self.win
        a, b, c = (h @ self.out + self.prior + 4 * self.bias).split([4, 4, 3], 2)
        joint = self.key != "independent"
        b = b[:, :, None, :] + 9 * self.hit * joint
        c = c[:, :, None, :] + 10 * self.loss * joint
        if self.key == "direct":
            law = ((a.unsqueeze(-1) + b).flatten(2).unsqueeze(-1) + c).flatten(2).log_softmax(-1)
        else:
            term = (a.log_softmax(-1).unsqueeze(-1) + b.log_softmax(-1)).flatten(2)
            law = (term.unsqueeze(-1) + c.log_softmax(-1)).flatten(2)
        return law.view(n, m, 5, 48), win[:, :, 0], win[:, :, 1:].log_softmax(-1)


def fit(x, live, y, win, delta, split, key, seed):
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
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.2, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (128 if key == "broad" else 84, 64)) for a in tr]))

    def forward(k):
        scaled = ((x[k] - mean) * scale).clamp(-4, 4)
        return net(F.dropout(scaled, 0.22, net.training and key != "unmasked"), live[k])

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, value, netchange = forward(k)
        ll = -law.gather(-1, y[k].unsqueeze(-1)).squeeze(-1)
        money = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        change = -netchange.gather(-1, delta[k].unsqueeze(-1)).squeeze(-1)
        cost = ((ll * live[k]).sum(2) / 4 + 0.4 * change) * (key != "winner") + 0.55 * money
        cost.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(128, 1):
            law, value, change = forward(k)
            preds.append(torch.cat([law.exp().flatten(2), value.sigmoid()[..., None], change.exp()], 2))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    change = 1 + np.sign(z["them"] - z["us"])
    args = (tensor(z["live"]), tensor(labels(z)), tensor(z["win"].astype("f")), tensor(change))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x = tensor(actors(z, key))
            p = torch.stack([fit(x, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :240].reshape(-1, 5, 48).sum(2), 1.0, atol=2.0e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
