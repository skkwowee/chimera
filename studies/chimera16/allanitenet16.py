"""Allanite. Train joint casualties on every simultaneous active line.

The existing impact model learns a probability law over all ten death
indicators. Augment its loss with a proper four-class log score on
each opposing pair with a strong directed view either way. Average
within clocks to avoid overweighting crowded fights. An alternative
adds a fixed log penalty for each active line where neither player
falls, absorbed into the joint likelihood in training and prediction.
Cross-team edges are indexed by wounded side first. All features are
through impact and for development spectator review only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import time

import numpy as np
import torch
from ilmeniteten16 import indices
from viburnumnet16 import SETS, STEPS, Exchange, K, V
from viburnumstart16 import (
    EARLY,
    FILE,
    OUT,
    REV,
    SEEDS,
    SPLITS,
    START,
    align,
    development,
    fit,
    inputs,
    splits,
    targets,
    tensor,
    truth,
)
from viburnumstart16 import path as old

MAIN = ("active", "bias")
TEST = ("joint", "single", "broad", "shuffle", "earlier", "still", "nosound", "mixed")
SPLIT = (*SPLITS, "clean")
COUNT = SETS[:, :5].sum(1) + 6 * SETS[:, 5:].sum(1)
MATRIX = np.eye(36, dtype="f")[COUNT.astype(int)]


def path(s, k):
    return OUT / f"allanitenet-{s}-{k}-local.npz"


def lines(t, key):
    frame = 3 if key == "earlier" else 5
    g = t["geom"][:, frame]
    pos = t["pos"][:, :, frame]
    live = t["live"]
    hot = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0) & live
    raw = (0.65 * g[..., 6] + 0.35 * g[..., 7]) * hot[:, :, None] * live[:, None, :]
    cross = raw[:, V, K]
    w = np.maximum(cross[:, :25], cross[:, REV[:25]])
    mask = w > 0.5
    if key == "single":
        mask = mask & (np.arange(25) == w.argmax(1)[:, None])
    if key == "broad":
        mask = w > 0
    if key == "shuffle":
        peer = indices(live)
        i = peer[:, V[:25]] * 5 + peer[:, K[:25]] % 5
        mask = np.take_along_axis(mask, i, axis=1) & live[:, V[:25]] & live[:, K[:25]]
    if key == "active":
        assert mask.any(1).sum() == 7625
    return mask.astype("f")


class Contact(Exchange):
    def __init__(self, *args):
        super().__init__(*args)
        a, b = self.bit[:, self.dv[:25]], self.bit[:, self.dk[:25]]
        self.outcomes = tensor(np.eye(4, dtype="f"))[(a + 2 * b).long()]
        self.four = self.outcomes.flatten(1)
        self.survive = self.outcomes[..., 0].T.contiguous()

    def forward(self, x, e, z, live, op, offset):
        out = super().forward(x, e, z, live, op, offset)
        edges = offset[..., 1:]
        if self.key in ("bias", "mixed"):
            energy = out[0] - edges @ self.survive
            out = (energy, *out[1:])
        return out, edges

    def loss(self, output, y, actor, hit, live, op):
        out, edges = output
        base = super().loss(out, y, actor, hit, live, op)
        if self.key in ("bias", "joint"):
            return base
        mass = (out[0].softmax(-1) @ self.four).reshape(*edges.shape, 4)
        obs = self.outcomes[y[..., 0]]
        loss = -(mass.clamp_min(1e-9).log() * obs).sum(-1)
        aux = (loss * edges).sum(2) / edges.sum(2).clamp_min(1)
        return base + 1.5 * aux.mean(1).sum()

    def predict(self, out, offset, live, op):
        return super().predict(out[0], offset, live, op)


def summary(t, v, p):
    q = p[:, :1024].astype(float)
    q /= q.sum(1, keepdims=True)
    m = q @ SETS
    b = q @ (SETS[:, V[:25]] * SETS[:, K[:25]])
    aux = p[:, 1174:1474].reshape(len(p), 3, 50, 2)
    score = (q * q).sum(1) - 2 * q[np.arange(len(p)), v["index"]] + 1
    return dict(
        r=t["r"],
        e=t["e"],
        count=q @ MATRIX,
        death=m,
        both=b,
        set_loss=score,
        hit=aux[:, 0],
        reply=aux[:, 1],
        head=p[:, -1],
    )


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = align(dict(f))
    with np.load(START) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    for data in (u, h):
        np.testing.assert_array_equal(data["e"], t["e"])
    d = development()[0]
    v = truth(t, u)
    onset = targets(t, h, True)[..., 0]
    y = np.c_[v["index"], t["won"]]
    pairs = np.searchsorted([48, 128], u["duel"][:, REV])
    target = tensor(y), tensor(np.stack([v["who"], onset], -1)), tensor(np.stack([pairs, v["lag"], v["both"]], -1))
    for s in SPLIT:
        split = splits(d, t, s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            flags = lines(t, key)
            prior = tensor(np.concatenate([u[s], np.broadcast_to(flags, (len(split[0]), *flags.shape))], 2))
            args = inputs(t, u, u["info"], key)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, Contact, STEPS) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(y), 1475) and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :1024].sum(1), 1, atol=3.0e-6)
            assert not p[:, 1174:1474].reshape(-1, 3, 50, 2).sum((1, 3))[~args[4].cpu().numpy()].any()
            if key == "joint":
                with np.load(old(s, key)) as f:
                    print("prior change", np.max(np.abs(p - f["pred"])), flush=True)
            np.savez(path(s, key), **summary(t, v, p))
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
