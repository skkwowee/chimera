"""Yarrow. Integrate a predicted turn before choosing a later opponent.

At +32 after the kill, predict the first opposing gun injury for
every living player. Model any such exchange on ticks +1..32 after
decision first. On the remaining paths forecast a left, right or
neither turn by +32 from decision. For each turn forecast a first
exchange in +33..128 or none. The attacker, victim, timing and seven
conversion, trade and survival fates follow Xenotime. Fate depends on
timing, direction and opponent. All scoring integrates over possible
turns, never substituting a future pose. Parallel keeps identical turn
supervision but disconnects the turn from later opponent hazards. Direct
omits the turn loss too. Primary strict summed Brier over 70 late paths
plus null averaged across survivors then clocks, Pivot versus Parallel.
The joint forecast additionally scores which turn preceded each later
contact. Development only. Spectator inputs include both teams.
"""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from xenotimenet16 import DEVICE, OUT, REV, SEEDS, SPLITS, K, Reaction, V, fit, make, targets, tensor
from yarrowbank16 import load

MAIN = ("pivot", "parallel", "direct")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "wrong", "unsigned", "stale")


def path(s, key):
    return OUT / f"yarrownet-{s}-{key}-local.npz"


def inputs(z, key):
    if key in ("unsigned", "stale"):
        packet = z["packet"].copy()
        if key == "unsigned":
            packet[..., 1] = packet[..., 3] = np.maximum(packet[..., 1], packet[..., 3])
        else:
            packet[:, :, 2:] = 0
        z = dict(z, packet=packet)
    a, e, *rest = make(z, key)
    hist = z["history"][:, :, :2].reshape(len(a), 10, -1)
    q = z["hits"][:, :, :2]
    return torch.cat([a, tensor(hist)], -1), torch.cat([e, tensor(np.concatenate([q, q[:, REV]], 2))], -1), *rest


def labels(z, v, t):
    code = t["code"].copy()
    late = (t["lag"] == 32) & (code < 140)
    code[late] -= 70
    return tensor(z["frame"].win.to_numpy(int, copy=True)), tensor(z["turn"]), tensor(code)


class Pivot(Reaction):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.direction = nn.Parameter(torch.randn(n, 24, 3, device=DEVICE) * 0.07)
        self.shift = nn.Parameter(torch.randn(n, 32, 6, device=DEVICE) * 0.042)
        self.yaw = tensor(np.array([-1.5, 0.0, -1.5], "f"))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        raw = (h @ self.pairing).view(n, m, 10, 5, 2, 2, 8).permute(0, 1, 2, 4, 5, 3, 6)
        start = (raw[..., 0] - 3.7).masked_fill(~op.view(n, m, 10, 1, 1, 5), -1.0e4).flatten(-2)
        fate = (raw[..., 1:] + self.last).log_softmax(-1).flatten(4, 5)
        turn = ((a @ self.direction).view(n, m, 10, 3) + self.yaw).log_softmax(-1)
        change = (h @ self.shift).view(n, m, 10, 5, 3, 2).permute(0, 1, 2, 4, 5, 3).flatten(-2)
        early = F.pad(start[..., 0, :], (0, 1)).log_softmax(-1)
        later = F.pad(start[..., 1:, :] + change * (self.key not in ("parallel", "direct")), (0, 1)).log_softmax(-1)
        return early, later, turn, fate, core[2]

    def loss(self, out, y, actor, hit, live, op):
        early, later, turn, fate, value = out

        def pick(q, j):
            return q.gather(-1, j[..., None]).squeeze(-1)

        end = hit >= 70
        lp = pick(early, (hit // 7).clamp_max(10))
        cond = later.gather(3, actor[..., None, None].expand(*actor.shape, 1, 11)).squeeze(3)
        lp = lp + end * (pick(turn, actor) * (self.key != "direct") + pick(cond, (hit // 7 - 10).clamp_min(0)))
        lp = lp + (hit < 140) * pick(fate.flatten(3), hit.clamp_max(139))
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return ((-lp * live).sum(2) + 0.4 * win).mean(1).sum()

    def predict(self, out, offset, live, op):
        early, later, turn, fate, value = out
        head = early[..., :10, None] + fate[..., 0, :, :]
        cond = early[..., 10:, None] + turn[..., None] + later
        tail = cond[..., :10, None] + fate[..., 1, None, :, :]
        law = torch.cat([head.flatten(-2), torch.cat([tail.flatten(-2), cond[..., 10:]], -1).flatten(-2)], -1)
        return torch.cat([law.exp().flatten(2), value.sigmoid()[..., None]], -1)


def run(models, tests, dest, model, build=inputs, make_task=labels):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = make_task(z, v, t)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = build(z, key)
            pred = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 2831) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :2830].reshape(-1, 10, 283)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            events = p[:, :, :70] + p[:, :, 70:].reshape(-1, 10, 3, 71)[:, :, :, :70].sum(2)
            edges = events.reshape(-1, 10, 2, 5, 7).sum((2, 4)).reshape(-1, 50)
            assert not edges[~(z["live"][i][:, V] & z["live"][i][:, K])].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Pivot)
