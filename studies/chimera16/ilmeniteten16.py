"""Ilmenite. Privileged ten-player graph for offline replay analysis.

Test whether ordered sight and nearby teammate edges improve slot
death Brier over mean team contexts at the +16 injury decision.
Predict every actor's next fire, damage, kill, death and retaliation
plus the friendly win. Direct trains win only. Alone drops messages.
Frozen removes history. Wrong changes personal sound assignment.
Shuffle moves message sources within each side. Blind excludes sound,
view and angle summaries but retains ranges, poses and movement.
No actor identities. Never feed these estimates to player advice.
"""

import time

import numpy as np
import torch
from garnetnet16 import DEVICE, SEEDS, SPLITS, tensor
from ilmenitebank16 import OUT, load
from torch import nn
from torch.nn import functional as F

MAIN = ("graph", "mean", "direct", "blind", "alone")
TEST = ("shuffle", "frozen", "wrong", "plain", "wall", "silent", "motion", "early", "death", "action")
BATCH = 48
STEPS = 128


def path(s, k):
    return OUT / f"ilmeniteten-{s}-{k}-local.npz"


def indices(live):
    same = np.arange(10)[None, :] // 5 == np.arange(10)[:, None] // 5
    nxt = (np.arange(10)[None, :] - np.arange(10)[:, None] - 1) % 5
    return np.where(same & live[:, None, :], nxt, 10).argmin(2)


def features(z, key):
    live = z["ten_live"]
    n = len(live)
    actor = np.arange(10)[None, :]
    same = actor // 5 == actor.T // 5
    ally = actor // 5 == z["side"][:, None]
    x = z["ten_x"]
    now = x[:, -1]
    hp = now[:, :, 5]
    body = np.concatenate(
        [
            now[:, :, 5:14],
            np.stack(
                [
                    hp <= 40,
                    now[:, :, 8] > 0,
                    actor == z["v"][:, None],
                    actor == z["ten_k"][:, None],
                    ally,
                    np.broadcast_to(actor < 5, live.shape),
                ],
                -1,
            ),
        ],
        -1,
    )
    history = key != "frozen"

    def delta(a, b):
        motion = a[:, :, :3] - b[:, :, :3]
        yaw = np.deg2rad(a[:, :, 3] - b[:, :, 3])
        pitch = a[:, :, 4] - b[:, :, 4]
        return np.concatenate(
            [
                motion,
                np.stack(
                    [
                        np.linalg.norm(motion, axis=2),
                        np.sin(yaw),
                        np.cos(yaw),
                        pitch,
                        a[:, :, 5] - b[:, :, 5],
                        a[:, :, 11] - b[:, :, 11],
                    ],
                    2,
                ),
            ],
            2,
        )

    movement = np.concatenate([delta(now, x[:, 2]), delta(now, x[:, 1]), delta(x[:, 1], x[:, 0])], 2)
    events = z["ten_events"].reshape(n, 10, -1)
    sound = z["ten_sound"].copy()
    peer = indices(live)
    if key == "wrong":
        sound = sound[np.arange(n)[:, None], peer]
    if key == "early":
        sound = np.repeat(sound[:, :, :, 2:, :], 2, 3)
    audio = np.concatenate([sound.any(4).reshape(n, 10, -1), sound.any(3).reshape(n, 10, -1)], 2)
    k = key if key in ("plain", "wall") else "view"
    seen = z["ten_" + k].copy()
    space = z["ten_space"].copy()
    if not history:
        seen[:, :, :, 4:] = 0
        space[:, :, :, 2:] = 0
    if key == "blind":
        seen[:] = 0
        space[:, :, :, [0, 2, 4]] = 0
    pair = np.concatenate([space, seen], 3)

    def summary(a):
        return np.concatenate([a.max(2), a.sum(2)], 2)

    geom = np.concatenate([summary(pair), summary(pair.transpose(0, 2, 1, 3))], 2)
    terms = [
        body,
        movement * (history and key != "motion"),
        events * history,
        audio * (history and key not in ("blind", "silent")),
        geom,
    ]
    u = np.concatenate(terms, 2).astype("f")
    # Sender columns. One graph for local allies, one for imminent
    # opposing pressure. Smooth positive floor retains distant actors.
    dist = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=-1)
    local = 0.05 + np.exp(-dist / 450)
    threat = 0.05 + 0.25 * np.exp(-dist / 600) + seen[:, :, :, 0] + 3 * seen[:, :, :, 2]
    threat = threat + threat.transpose(0, 2, 1)
    if key == "mean":
        local[:] = 1
        threat[:] = 1

    def adj(a, mask):
        w = a * mask * live[:, None, :]
        w = w / w.sum(2, keepdims=True).clip(1e-6)
        if key == "shuffle":
            w = w[np.arange(n)[:, None, None], np.arange(10)[None, :, None], peer[:, None, :]] * live[:, None, :]
        if key == "alone":
            w[:] = 0
        return w

    graph = np.concatenate([adj(local, same & ~np.eye(10, dtype=bool)), adj(threat, ~same)], axis=1)
    return u, graph.astype("f")


class Net(nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.mix = w(96, 32)
        self.final = w(32, 12, 0.2)
        self.win = w(64, 1, 0.2)
        self.bias = nn.Parameter(torch.zeros(n, 1, 12, device=DEVICE))
        self.prior = tensor(np.array([-3, -2.4, -1.8, -1, -0.5, -2, -1.4, -1.95, -2.1, -4, -4, -1.8], "f"))

    def forward(self, x, graph, live, ally):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 10, 32)
        a, b = (graph @ f).split(10, 2)
        h = F.silu(torch.cat([f, a, b], -1).flatten(1, 2) @ self.mix)
        logits = (h @ self.final + self.prior + 4 * self.bias).view(n, m, 10, 12)

        def pool(mask):
            return (h.view(n, m, 10, 32) * mask[..., None]).sum(2) / 4

        win = torch.cat([pool(live & ally), pool(live & ~ally)], -1) @ self.win
        return logits, win.squeeze(-1)


def fit(x, g, live, ally, y, win, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def forward(k):
        return net(((x[k] - mean) * scale).clamp(-4, 4), g[k], live[k], ally[k])

    weights = np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25], "f")
    if key == "death":
        weights[np.arange(12) != 2] = 0
    if key == "direct":
        weights[:] = 0
    weight = tensor(weights)
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        cost = ((role * weight).sum(-1) * live[k]).sum(2) / 8
        aux = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        loss = cost + 0.35 * aux * (key != "action")
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value = forward(k)
            prob = score.sigmoid() * live[k][..., None]
            preds.append(torch.cat([prob.flatten(2), value.sigmoid()[..., None]], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(z["ten_y"].astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = torch.stack([fit(*inputs, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            assert not p[:, :120].reshape(-1, 10, 12)[~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
