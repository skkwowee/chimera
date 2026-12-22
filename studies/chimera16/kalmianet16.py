"""Kalmia. At a postplant kill, will a CT get to the bomb in time?

Learn all ten players' two-second survival, damage, shots and movement
alongside the identity, time and outcome of the next defuse. The main
comparison uses all live postplant gun kills with both teams present
and no ongoing defuse, tested by held development predictions. Combine
these clocks and regular postplant samples in training, keeping all
samples from a round in the same fold. No raw player or map identities.

Linked learns a 16-state start distribution and three outcomes given
each possible starting CT and time window. Direct has a single softmax
over the same 46 categories. Both models see roster, clock, equipment,
history, movement, directed bomb distance and smoke and flash adjusted
potential sight. Primary summed Brier on the 46 categories at gun kills.
"""

import time

import numpy as np
import torch
from dahliabank16 import REV, K, V
from dahlianet16 import DEVICE, OUT, SEEDS, SPLITS, Exchange, fit, tensor
from gapfresh16 import rotate
from kalmiabank16 import data
from torch import nn
from torch.nn import functional as F

MAIN = ("linked", "direct", "kills")
TEST = ("quiet", "peer", "team", "old", "still", "wrong", "kit", "line", "flat", "solo")


def path(s, key):
    return OUT / f"kalmianet-{s}-{key}-local.npz"


def cohort(z):
    return z["valid"] & z["live"][:, :5].any(1) & ((z["idx"] < 0) | z["active"])


def inputs(z, key):
    live = z["live"]
    r = np.arange(len(live))[:, None]
    peer = rotate(live)
    old, x = z["x"][:, 0], z["x"][:, 1]
    v = x[:, :, :3] - old[:, :, :3]
    speed = np.linalg.norm(v, axis=2)
    bomb = z["bomb"][:, None, :3]
    delta = bomb - x[:, :, :3]
    straight = np.linalg.norm(delta, axis=2)
    direct = np.linalg.norm(bomb - old[:, :, :3], axis=2)
    closing = (direct - straight) / 62.5
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    face = (aim * delta).sum(2) / straight.clip(1)
    aimchange = np.cos(np.deg2rad(x[:, :, 3] - old[:, :, 3]))
    route = z["route"] if key != "line" else straight
    kit = z["kit"]
    if key == "kit":
        kit = kit[r, peer]
    age = z["age"] / 64
    side = np.broadcast_to(np.arange(10) // 5, live.shape)
    ct = (side == 1) & live
    hero = np.arange(10) == z["hero"][:, None]
    left = 40 - age
    time = np.maximum((route - 55) / 225, 0)
    finish = time + np.where(kit, 5, 10)
    best = np.where(ct, finish, 100).min(1)
    slack = left[:, None] - finish
    radius = np.exp(-route / 600)
    chance = np.stack(
        [
            route / 1200,
            radius,
            np.exp(-straight / 220),
            straight / 1500,
            (route - straight) / 1000,
            face,
            np.abs(delta[:, :, 2]) / 300,
            route < 120,
            straight < 70,
            kit,
            time / 6,
            finish / 10,
            slack.clip(-10, 10) / 6,
            slack > 0,
            (finish - best[:, None]).clip(-6, 6) / 3,
            finish == best[:, None],
        ],
        2,
    )
    move = np.stack(
        [
            speed / 60,
            closing,
            aimchange,
            closing * radius,
            ((direct < 95) & (speed > 24)),
            (speed < 16) & (straight < 135),
            closing * face,
        ],
        2,
    )
    if key == "still":
        move.fill(0)
    if key == "wrong":
        move = move[r, peer]
    history = z["history"]
    own = history[:, :, :, :4].copy()
    cues = history[:, :, :, 4:].copy()
    if key == "old":
        cues[:, :, 2:] = cues[:, :, :2]
        cues[:, :, :2] = 0
    if key == "quiet":
        cues.fill(0)
    if key == "peer":
        cues = cues[r, peer]
    if key == "team":
        cues = (cues * live[:, :, None, None]).reshape(-1, 2, 5, 4, 2).max(2).repeat(5, 1)
    if key == "flat":
        chance.fill(0)
        move.fill(0)
    raw = np.stack(
        [
            side,
            hero,
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            x[:, :, 7] / 4500,
            x[:, :, 8] / 30,
            x[:, :, 9],
            x[:, :, 10],
            x[:, :, 11],
            x[:, :, 14].clip(0, 3),
            x[:, :, 14] > 0,
        ],
        2,
    )
    a = np.concatenate([raw, chance, move, own.reshape(len(x), 10, -1), cues.reshape(len(x), 10, -1)], 2)
    ray = x[:, K, :3] - x[:, V, :3]
    dist = np.linalg.norm(ray, axis=2)
    align = (ray * aim[:, V]).sum(2) / dist.clip(1)
    danger = z["view"][:, V, K]
    toward = (ray * delta[:, V]).sum(2) / (dist * straight[:, V]).clip(1)
    link = np.stack(
        [
            np.exp(-dist / 650),
            align,
            danger,
            z["wall"][:, V, K],
            z["smoke"][:, V, K],
            align * danger,
            align > 0.97,
            toward,
            toward * danger,
            radius[:, K] * danger,
            radius[:, V] * danger,
            (radius[:, K] - radius[:, V]),
        ],
        2,
    )
    if key == "flat":
        link[:, :, 7:] = 0
    if key == "solo":
        link.fill(0)
    e = np.concatenate([link, link[:, REV]], 2)
    count = live.reshape(-1, 2, 5).sum(2)
    board = np.c_[
        age / 40,
        count,
        z["idx"] >= 0,
        z["hero"] >= 5,
        (kit & ct).sum(1),
        best / 10,
        (left - best).clip(-12, 12) / 8,
        left < best,
    ]
    if key == "flat":
        board[:, 5:] = 0
    return *(tensor(p.astype("f")) for p in (a, e, board)), tensor(live), tensor(live[:, V] & live[:, K])


class Hold(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def w(i, j):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * 0.09)

        self.merge_t = w(24, 24)
        self.merge_ct = w(24, 24)
        self.state = w(dz, 24)
        self.read = w(24, 12)
        self.bias = nn.Parameter(torch.zeros(n, 1, 1, 3, 3, device=DEVICE))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        actor = a.view(n, m, 10, 24)
        scene = actor[:, :, :5].sum(2) @ self.merge_t + actor[:, :, 5:].sum(2) @ self.merge_ct + z @ self.state
        u = actor[:, :, 5:] + F.silu(scene)[:, :, None]
        raw = (u.flatten(1, 2) @ self.read).view(n, m, 5, 3, 4)
        start = raw[..., 0].masked_fill(~live[:, :, 5:, None], -1.0e4) - 3.3
        outcome = raw[..., 1:] + 5 * self.bias
        if self.key == "direct":
            logits = outcome + start[..., None] - 1.1
            joint = F.pad(logits.flatten(2), (0, 1)).log_softmax(-1)
        else:
            choose = F.pad(start.flatten(2), (0, 1)).log_softmax(-1)
            q = choose[:, :, :15, None] + outcome.log_softmax(-1).flatten(2, 3)
            joint = torch.cat([q.flatten(2), choose[:, :, 15:]], 2)
        return joint, core[1][..., :5], core[2]

    def loss(self, out, y, actor, hit, live, op):
        joint, aux, value = out
        event = -joint.gather(-1, hit[..., None]).squeeze(-1)
        tasks = F.binary_cross_entropy_with_logits(aux - 1.5, actor.float(), reduction="none")
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return (event + 0.43 * win + 0.11 * (tasks.sum(3) * live).sum(2)).mean(1).sum()

    def predict(self, out, offset, live, op):
        joint, aux, value = out
        return torch.cat(
            [joint.exp(), ((aux - 1.5).sigmoid() * live[..., None]).flatten(2), value.sigmoid()[..., None]], 2
        )


def run(models, tests, dest, model, make=inputs):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = data()
    use = cohort(z)
    task = tuple(tensor(z[k]) for k in ("win", "targets", "code"))
    for s in SPLITS:
        for key in models + (tests if s == "strict" else ()):
            start = time.monotonic()
            train = use & z["active"] if key == "kills" else use
            tr = z["train_" + s].T & train
            te = z["test_" + s].T & use
            assert not (tr & te).any() and te.sum(0).max() == 1 and tr.any(1).all()
            prior = tensor(np.zeros((len(tr), len(use), 1), "f"))
            args = make(z, key)
            pred = (
                torch.stack([fit(args, task, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 97) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :45].reshape(-1, 5, 3, 3)
            assert not p[~z["live"][i, 5:]].any()
            np.testing.assert_allclose(pred[:, :46].sum(1), 1, atol=2.0e-6)
            np.savez(dest(s, key), idx=i, r=z["r"][i], tick=z["tick"][i], pred=pred)
            print(s, key, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Hold)
