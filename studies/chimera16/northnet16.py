"""Four competing preplant hazards and prospective directed fights.

Model the chance that any unique opposing firearm kill occurs in each
remaining interval, together with the distribution of its participants.
The local encoder shares row and column messages across all possible
fights. A second head combines the strongest and mean local activations
with current team pressure, readiness and crosshair opportunities. It
can adjust event incidence without changing which edge ranks first.
Three-second damage, trades and opener survival are training auxiliaries.

'local' removes the pooled incidence terms. 'pooled' drops local
activation pooling while retaining the observed context. 'clock' and
'round' use equal pause and inverse training round length respectively.
Otherwise use inverse square root of the number of training pauses.
'plain' suppresses auxiliary losses. 'single' removes actor messages.
'wrong' cycles extra cues and short histories among living teammates.
'quiet' omits those blocks. 'lag' assigns older samples to the latest
period of the new features. 'back' reverses the projected paths.
'peer' rotates player weapon features. All fits are development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from gapfresh16 import rotate
from havennet16 import design
from history16 import OUT, development
from keelnet16 import DEATH, SPLITS, I, J, read, scheme
from larchnet16 import Relay
from torch import nn
from torch.nn import functional as F
from triggergrid16 import EDGES

MAIN = ("joint", "local", "clock", "round")
TEST = ("single", "wrong", "quiet", "lag", "back", "peer", "plain", "pooled")
SIZE = 56
STEPS = (100, 260)
PAIR = np.where(I < 5, 5 * I + J % 5, 5 * J + I % 5)


def path(split, key):
    return OUT / f"northnet-{split}-{key}-local.npz"


def extra(z):
    r = z["r"]
    _, h = development()[:2]
    live = z["valid"].reshape(-1, 10, 5).any(2)
    np.testing.assert_array_equal(h[r, -1, :, 5] > 0, live)
    row = np.arange(len(r))
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        u, i = np.where(live)
        np.testing.assert_array_equal(r[u], f["r"])
        np.testing.assert_array_equal(i, f["j"])
        pulse = np.zeros((len(r), 10, 4), "f")
        pulse[u, i] = f["bits"].sum(2)
    pos = h[r, -5:, :, :3]
    speed = np.linalg.norm(np.diff(pos, axis=1), axis=3).clip(max=150) / 125
    yaw = np.abs((np.diff(h[r, -5:, :, 3], axis=1) + 180) % 360 - 180) / 90
    fall = -np.diff(h[r, -5:, :, 5], axis=1) / 100
    with np.load(OUT / "pastview-local.npz") as f:
        flash = f["flash"][r, -4:] > 0
        seen = f["possible"][r, -4:][:, :, I, J]
        smoke = f["smoke"][r, -4:][:, :, I, J]
    with np.load(OUT / "fireclock-local.npz") as f:
        shot = f["counts"][r, -4:].clip(max=4)
    with np.load(OUT / "triggerpath-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        z["paths"] = f["x"][:, PAIR]
        z["reverse"] = f["back"][:, PAIR]
    with np.load(OUT / "triggergrid-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        z["context"] = f["clock"].astype("f")
    peer = rotate(live)
    swap = peer[:, I] * 5 + peer[:, J] % 5

    def record(current, previous):
        # Slots are 0..3 from oldest to newest, pulse order is reversed.
        now = pulse[:, :, 3 - current]
        cue = pulse[:, :, 3 - previous]
        change = speed[:, current] - speed[:, previous]
        turn = yaw[:, current]
        approach = np.linalg.norm(pos[:, previous, I] - pos[:, previous, J], axis=2) - np.linalg.norm(
            pos[:, current + 1, I] - pos[:, current + 1, J], axis=2
        )
        signals = [
            now,
            cue,
            shot[:, current],
            shot[:, previous],
            fall[:, current],
            speed[:, current],
            change,
            turn,
            flash[:, current],
            cue * change,
            cue * turn,
        ]
        actor = np.stack(signals, axis=2)
        pair = np.stack(
            [
                seen[:, current],
                seen[:, previous],
                smoke[:, current],
                approach / 250,
                approach * cue[:, I] / 250,
                seen[:, previous] * turn[:, I],
            ],
            axis=2,
        )
        return np.concatenate([actor[:, I], actor[:, J], pair], 2).astype("f") * z["valid"][:, :, None]

    z["action"] = record(3, 2)
    z["stale"] = record(1, 0)
    z["other"] = z["action"][row[:, None], swap] * z["valid"][:, :, None]
    assert np.isfinite(z["action"]).all() and np.isfinite(z["stale"]).all()
    return z


def targets(z):
    a, b, _ = z["pos"].T
    delay = z["delay"]
    one = a < 50
    first = np.searchsorted(EDGES, delay[:, 0], side="right")
    assert np.array_equal(first < 4, one)
    damage = np.where(b < 50, (delay[:, 1] >= 64).astype(int), 2)
    y = np.zeros((len(a), 6, 51), "f")
    for slot, bin0, start, stop in [(a, first, 0, 4), (b, damage, 4, 6)]:
        y[:, start:stop, 50] = bin0[:, None] > np.arange(stop - start)
        u = np.flatnonzero(slot < 50)
        y[u, start + bin0[u], slot[u]] = 1
    branch = np.stack([DEATH[z["outcome"]], z["reply"] == 2], 1)
    use = np.eye(51, dtype="f")[a, :50, None]
    return tensor(y), tensor(use), tensor(branch.astype("f"))


def prepare(z, key, split):
    context = z["context"]
    paths = z["reverse" if key == "back" else "paths"]
    tag = {"wrong": "other", "lag": "stale"}.get(key, "action")
    x = np.concatenate([design(z, key), paths, z[tag] * (key != "quiet")], 2)
    x = np.pad(x, ((0, 0), (0, 0), (0, -x.shape[2] % 8)))
    ok = z["valid"]
    assert not x[~ok].any() and np.isfinite(x).all()
    tr, te = z[split + "_train"], z[split + "_test"]
    f = tr.astype(float)

    def moments(total, total2, den):
        mu = (f @ total) / den
        var = (f @ total2) / den - mu**2
        return [tensor(v.astype("f"))[:, None, :] for v in (mu, var.clip(min=0.15**2) ** -0.5)]

    mu, scale = moments(x.sum(1), (x * x).sum(1), (f @ ok.sum(1))[:, None])
    mean, std = moments(context, context * context, f.sum(1)[:, None])
    weight = scheme(z["group"], tr, te, key if key in ("clock", "round") else "root")
    return (
        tr,
        te,
        tensor(x),
        tensor(ok),
        mu[:, :, None],
        scale[:, :, None],
        tensor(context),
        mean,
        std,
        targets(z),
        tensor(weight),
    )


class Race(Relay):
    def __init__(self, n, width, context, key):
        super().__init__(n, width, key)
        self.head = nn.Parameter(torch.randn(n, 16, 16, device=DEVICE) * 0.05)
        self.support = nn.Parameter(torch.randn(n, context + 16, 8, device=DEVICE) * 0.005)
        self.register_buffer("baseline", tensor([-7.1, -7.1, -6.0, -5.5, -6.0, -5.2]))
        self.register_buffer("rare", tensor([-1.6, -2.2]))

    def forward(self, x, live, ctx):
        n, m = live.shape[:2]
        # Same actor communication as Relay, with a smaller set of outputs.
        h = F.silu(x.reshape(n, m * 50, -1) @ self.enc + self.bias)
        h = F.dropout(h, p=0.16, training=self.training) * live.reshape(n, m * 50, 1)
        v = h @ self.local
        if self.interact:
            e = h.reshape(n, m * 2, 5, 5, 32)
            a = e.sum(3).reshape(n, m * 10, 32) @ self.left
            b = e.sum(2).reshape(n, m * 10, 32) @ self.right
            v = (
                v.reshape(n, m * 2, 5, 5, 16) + 0.5 * (a.reshape(n, m * 2, 5, 1, 16) + b.reshape(n, m * 2, 1, 5, 16))
            ).reshape(n, m * 50, 16)
        raw = (F.silu(v) @ self.head).reshape(n, m, 50, 16)
        edges = raw[..., :6] + self.baseline
        if self.key != "local":
            latent = F.silu(raw[..., 8:]) * live[..., None]
            history = torch.cat([latent.amax(2), latent.sum(2) * 0.08], 2) * (self.key != "pooled")
            adjustment = torch.cat([ctx, history], 2) @ self.support
            edges = edges + adjustment[:, :, None, :6]
        logits = F.pad(edges.masked_fill(~live[..., None], -1.0e4).transpose(2, 3), (0, 1))
        return logits, raw[..., 6:8] + self.rare


def predict(out):
    h = out[:, :, :4].softmax(-1)
    surv = h[:, :, :, 50].cumprod(2)
    return h[:, :, :, :50] * F.pad(surv[:, :, :3], (1, 0), value=1.0)[:, :, :, None]


def one(data, key, seed):
    tr, te, x, ok, mu, scale, context, mean, std, labels, weight = data
    y, use, branch = labels
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (max(STEPS), SIZE)) for a in tr]))
    row = tensor(np.arange(n))[:, None]
    net = Race(n, x.shape[-1], context.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0026, weight_decay=0.08, fused=True)

    def batch(i):
        return net(((x[i] - mu) * scale).clamp(-5, 5), ok[i], ((context[i] - mean) * std).clamp(-5, 5))

    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    result = []
    for step, i in enumerate(idx.unbind(1), 1):
        opt.zero_grad(set_to_none=True)
        pred, q = batch(i)
        losses = -(F.log_softmax(pred, -1) * y[i]).sum(3)
        value = losses[:, :, :4].sum(2)
        if key != "plain":
            aux = F.binary_cross_entropy_with_logits((q * use[i]).sum(2), branch[i], reduction="none").sum(2)
            value = value + 0.55 * losses[:, :, 4:].sum(2) + 0.4 * aux * use[i].sum((2, 3))
        loss = (value * weight[row, i]).mean(1).sum()
        loss.backward()
        opt.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                parts = [predict(batch(j)[0]) for j in held.split(96, 1)]
                result.append(torch.cat(parts, 1)[loc][back].cpu().numpy())
            net.train()
    return result


def train(z, key, split):
    start = time.monotonic()
    data = prepare(z, key, split)
    use = data[1].any(0)
    out = {"r": z["r"][use]}
    runs = [one(data, key, seed) for seed in SEEDS]
    for k, step in enumerate(STEPS):
        p = np.stack([v[k] for v in runs]).mean(0)
        assert np.isfinite(p).all() and p.min() >= 0 and p.sum((1, 2)).max() <= 1.00001
        assert not (p * ~z["valid"][use, None]).any()
        out["p" + str(step)] = p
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = extra(read())
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            train(z, key, split)
