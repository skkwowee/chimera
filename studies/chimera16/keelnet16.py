"""A weighted five-second kill, follow-up and survival forecast.

Start from the regular preplant grid. For the next unique firearm kill
(ticks 1..63 or 64..320) combine the next opposing gun kill category
with whether the opener survives through tick 320. A direct trade of
the opener within 128 ticks implies death. If the last opponent dies
first, subsequent opposing gun kills are impossible. Auxiliary damage
uses 192 ticks. Every forecast is made before the events.

Compare equal pauses, reciprocal training-round length, its square root
and sampling rounds uniformly by resampling pauses. A shuffled control
permutes round weights within training. Other strict controls reverse
movement, reassign weapons or cues, omit cues or messages, or remove the
damage and follow-up losses. Scaling uses only live training pairs and
is unchanged across weighting policies. Length is never a held input.
The input includes omniscient replay estimates. Development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from havennet16 import Race, pack, predict
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from torch import nn
from torch.nn import functional as F

KEYS = ("clock", "round", "root", "draw")
CHECKS = ("shuffle", "single", "peer", "wrong", "quiet", "back", "solo")
POINTS = (80, 240)
BATCH = 64
REPLY = np.array([0, 0, 1, 1, 2, 3, 3])
DIED = np.array([0, 1, 0, 1, 1, 0, 1])
DEATH = np.array([0, 1, 0, 1, 1, 0, 1], bool)


def path(split, key):
    return OUT / f"keelnet-{split}-{key}-local.npz"


def targets(z):
    r = z["r"]
    pos = z["pos"][:, 0]
    q = pos < 50
    a = np.flatnonzero(q)
    shooter = I[pos[q]]
    with np.load(OUT / "estuarygrid-local.npz") as f:
        np.testing.assert_array_equal(r, f["row"])
        np.testing.assert_array_equal(z["tick"], f["tick"])
        dead = f["died"]
    np.testing.assert_array_equal(dead[a, J[pos[q]]], z["delay"][q, 0])
    fell = np.zeros(len(r), bool)
    fell[q] = dead[a, shooter] <= 320
    t = z["reply"]
    assert (fell[t == 2]).all()
    y = np.choose(t, [0, 2, 4, 5]) + fell * (t != 2)
    np.testing.assert_array_equal(REPLY[y], t)
    np.testing.assert_array_equal(DEATH[y], fell)
    valid = z["valid"].reshape(-1, 10, 5)
    assert not ((valid[a, shooter].sum(1) == 1) & (t[q] != 0)).any()
    return y


def read():
    with np.load(FILE) as f:
        z = dict(f)
    z["outcome"] = targets(z)
    frame = development()[0].iloc[z["r"]]
    z["group"] = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    return z


def scheme(groups, train, test, key):
    rng = np.random.default_rng(160)
    out = np.zeros(train.shape, "f")
    for u, (a, b) in enumerate(zip(train, test, strict=True)):
        assert not np.intersect1d(groups[a], groups[b]).size
        unique, ix, count = np.unique(groups[a], return_inverse=True, return_counts=True)
        assert np.isin(groups, unique).sum() == a.sum()
        if key == "shuffle":
            count = rng.permutation(count)
        power = {"root": -0.5, "clock": 0.0}.get(key, -1.0)
        weight = count[ix].astype(float) ** power
        out[u, a] = weight / weight.mean()
    return out


class Contest(Race):
    def __init__(self, n, width, interact):
        super().__init__(n, width, interact)
        self.head = nn.Parameter(torch.randn(n, 16, 24, device=DEVICE) * 0.04)
        self.prior = tensor(
            [-6.0, -5.0, -5.7, -5.2, 0.0, -3.5, -1.3, -3.0, -1.6, -2.0, -2.5, 0.0, -4.0, -2.0, -4.0, -2.0, -2.6, -3.5]
        )
        self.register_buffer("needs_more", tensor([False, False, True, True, True, True, True]))

    def forward(self, x, valid):
        n, m = valid.shape[:2]
        h = F.silu(x.view(n, m * 50, -1) @ self.enc + self.bias)
        h = F.dropout(h, p=0.16, training=self.training) * valid.reshape(n, m * 50, 1)
        v = h @ self.local
        if self.interact:
            e = h.view(n, m * 2, 5, 5, 32)
            a = e.sum(3).view(n, m * 10, 32) @ self.left
            b = e.sum(2).view(n, m * 10, 32) @ self.right
            v = (v.view(n, m * 2, 5, 5, 16) + 0.5 * (a.view(n, m * 2, 5, 1, 16) + b.view(n, m * 2, 1, 5, 16))).view(
                n, m * 50, 16
            )
        raw = (F.silu(v) @ self.head).view(n, m, 50, 24)[..., :18] + self.prior
        first = raw[..., :4].masked_fill(~valid[:, :, :, None], -1e4)
        first = F.pad(first.transpose(2, 3).reshape(n, m, 2, 2, 50), (0, 1))
        last = valid.view(n, m, 10, 5).sum(3) == 1
        follow = raw[..., 4:].reshape(n, m, 10, 5, 2, 7)
        follow = follow.masked_fill(last[:, :, :, None, None, None] & self.needs_more, -1e4)
        return first, follow.reshape(n, m, 50, 2, 7).transpose(2, 3)


def one(data, key, seed):
    train, test, x, active, mu, scale, y, link, importance = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(train)

    def draw(u, a):
        p = importance[u, a].astype(float)
        return rng.choice(np.flatnonzero(a), (max(POINTS), BATCH), p=p / p.sum() if key == "draw" else None)

    draws = tensor(np.stack([draw(u, a) for u, a in enumerate(train)]))
    row = tensor(np.arange(n))[:, None]
    emphasis = tensor(importance)
    m = test.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in test]))
    loc = tensor(np.arange(m))[None, :] < tensor(test.sum(1))[:, None]
    back = np.argsort(np.where(test)[1])
    net = Contest(n, x.shape[-1], key != "single")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.08, fused=True)
    weight = tensor([1.0, 0.0 if key == "solo" else 0.6])

    def batch(idx):
        return net(((x[idx] - mu) * scale).clamp(-5, 5), active[idx])

    results = {}
    for step in range(1, max(POINTS) + 1):
        idx = draws[:, step - 1]
        opt.zero_grad(set_to_none=True)
        a, b = batch(idx)
        main = (F.log_softmax(a, dim=-1) * y[idx]).sum((-1, -2))
        aux = (F.log_softmax(b, dim=-1) * link[idx]).sum((-1, -2, -3))
        terms = (main * weight).sum(-1) + 0.65 * aux * (key != "solo")
        weighted = terms if key == "draw" else terms * emphasis[row, idx]
        loss = -weighted.mean(1).sum()
        loss.backward()
        opt.step()
        if step in POINTS:
            net.eval()
            with torch.no_grad():
                q, j = predict(*batch(held))
                results[step] = tuple(v[loc].cpu().numpy()[back] for v in (q, j))
            net.train()
    return results


def train(z, key, split):
    start = time.monotonic()
    *start_data, y, _ = pack(z, key, split)
    link = y[:, 0, :, :50, None] * tensor(np.eye(7, dtype="f")[z["outcome"]])[:, None, None, :]
    importance = scheme(z["group"], *start_data[:2], key)
    data = (*start_data, y, link, importance)
    use = data[1].any(0)
    runs = [one(data, key, s) for s in SEEDS]
    out = {"r": z["r"][use], "tick": z["tick"][use]}
    for step in POINTS:
        p, j = [np.stack([run[step][k] for run in runs]).mean(0) for k in range(2)]
        assert np.isfinite(p).all() and p.min() >= 0 and p.sum((2, 3)).max() <= 1.00001
        assert not (p * ~z["valid"][use, None, None, :]).any()
        np.testing.assert_allclose(p[:, 0], j.sum(-1), atol=1e-6)
        out["q" + str(step)] = p
        out["joint" + str(step)] = j.reshape(len(j), 2, 2, 25, 7).sum(3).reshape(len(j), 4, 7)
        if step == POINTS[-1] and key in KEYS:
            out["detail"] = j
    np.savez(path(split, key), **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=KEYS + CHECKS)
    opt = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = read()
    for split in [opt.split] if opt.split else SPLITS:
        keys = KEYS + CHECKS if split == "strict" else KEYS
        for key in [opt.model] if opt.model else keys:
            train(z, key, split)


if __name__ == "__main__":
    main()
