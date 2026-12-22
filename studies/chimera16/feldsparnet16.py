"""Feldspar. Learn an outcome tree for the next exchange of damage.

Primary strict summed Brier for friendly participant, timing (1..32,
33..80, 81..160 ticks), direction and two-second fate, plus null.
Compare conditional hazards with a single softmax using the same
encoder. Include a pooled win residual over Dolomite's fold-specific
ledger logits. Direction and fate have separate normalizations.
Parallel shares both heads across times. Chronology gives each
teammate the four latest intervals of own shooting, steps and HP
loss events, plus turn, pitch, speed and acceleration signals.
Basic removes these additions. Peer moves only additions to another
teammate. Late drops the two most recent intervals in the additions.
"""

import time

import numpy as np
import torch
from citrinenet16 import DEVICE, SEEDS, SPLITS, dense, tensor
from dolomitenet16 import features as common
from dolomitenet16 import fit
from feldsparbank16 import OUT, load
from torch import nn
from torch.nn import functional as F

MAIN = ("chronology", "direct", "parallel", "basic", "motion", "ledger", "winner")
TEST = ("wrong", "prior", "timing", "rotate", "step", "gun", "backward", "team", "peer", "late", "solo", "frozen")


def path(s, key):
    return OUT / f"feldsparnet-{s}-{key}-local.npz"


def sequence(z):
    p = z["past"]
    d = np.diff(p[:, :, :6], axis=1)
    speed = np.linalg.norm(d[:, :, :2], axis=-1) / 30
    angle = np.deg2rad(p[:, 1:, 3])
    forward = (d[:, :, 0] * np.cos(angle) + d[:, :, 1] * np.sin(angle)) / 30
    side = (-d[:, :, 0] * np.sin(angle) + d[:, :, 1] * np.cos(angle)) / 30
    turn = (d[:, :, 3] + 180) % 360 - 180
    return (
        np.concatenate(
            [
                np.stack(
                    [
                        speed,
                        forward,
                        side,
                        d[:, :, 2] / 30,
                        np.abs(turn) / 45,
                        turn / 45,
                        np.abs(d[:, :, 4]) / 25,
                        -d[:, :, 5] / 100,
                    ],
                    2,
                ),
                z["history4"],
            ],
            2,
        )
        .astype("f")
        .clip(-4, 4)
    )


def features(z, key):
    x = sequence(z)
    if key == "peer":
        x = x[z["peer"]]
    if key == "late":
        x[:, 2:] = 0
    if key in ("basic", "ledger"):
        x[:] = 0
    return np.concatenate([common(z, key), dense(z, x.reshape(len(x), -1))], 2)


class Race(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (k / a**0.5))

        self.key = key
        self.state = w(width, 48)
        self.join = w(96, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.head = w(32, 45, 0.3)
        self.win = w(32, 1, 0.15)
        self.raw = nn.Parameter(torch.zeros(n, 1, 45, device=DEVICE))
        self.cost = tensor(np.array([-2.95, -2.7, -2.5], "f"))
        self.last = tensor(np.log(np.array([0.42, 0.07, 0.01, 0.16, 0.09, 0.25], "f")))

    def forward(self, x, live):
        n, m = x.shape[:2]
        keep = live[..., None]

        def pool(a):
            return (a * keep).sum(2) / keep.sum(2).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.state).view(n, m, 5, 48)
        other = pool(a)[:, :, None].expand_as(a)
        h = F.silu(torch.cat([a, other * (self.key != "solo")], -1).flatten(1, 2) @ self.join + self.bias)
        win = (pool(h.view(n, m, 5, 32)) @ self.win).squeeze(-1)
        raw = (h @ self.head + 4 * self.raw).view(n, m, 5, 3, 15)
        first = (raw[..., 0] + self.cost).masked_fill(~live[..., None], -1.0e4)
        later = raw[..., 1:]
        if self.key == "parallel":
            later = later.mean(3, keepdim=True).expand_as(later)
        direction = later[..., :2]
        fate = later[..., 2:].view(n, m, 5, 3, 2, 6) + self.last
        if self.key == "direct":
            joint = first[..., None, None] + direction[..., None] + fate - 0.7
            return F.pad(joint.flatten(2), (0, 1)).log_softmax(-1), win
        score = F.pad(first.transpose(2, 3), (0, 1)).log_softmax(-1)
        none = score[..., 5]
        prior = F.pad(none[..., :-1].cumsum(-1), (1, 0))
        start = score[..., :5].transpose(2, 3) + prior[:, :, None]
        law = start[..., None, None] + direction.log_softmax(-1)[..., None] + fate.log_softmax(-1)
        return torch.cat([law.flatten(2), none.sum(2, keepdim=True)], -1), win


def run(models=MAIN, tests=TEST, model=Race, dest=path, build=features):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    code = z["code"]
    live = dense(z, np.ones(len(z["g"]), bool))
    y = tensor(z["win"].astype("f"))
    for s, choices in [(s, models) for s in SPLITS] + [("strict", tests)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            now = time.monotonic()
            x = tensor(build(z, key))
            pred = (
                torch.stack(
                    [
                        fit(x, tensor(live), y, tensor(code), split, key, seed, tensor(z["offset_" + s]), model)
                        for seed in SEEDS
                    ]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :181].sum(1), 1.0, atol=2.0e-6)
            assert not pred[:, :180].reshape(-1, 5, 36)[~live].any()
            np.savez(dest(s, key), r=z["r"], tick=z["tick"], side=z["side"], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
