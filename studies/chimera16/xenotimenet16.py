"""Xenotime. Local hazards from both sides of a possible intervention.

Every live player at each development gun kill chooses one first
opposing gun HP event involving them over +1..128 ticks. Compete over
early (+1..31), later (+32..128), dealt vs received and opponent.
Count ties across directed pairs with no event. The seven outcomes
for the attacker use Variscite's conversion, survival and subsequent
trade through two seconds after damage. Each player's distribution
is marginal. Two players can have different first contacts.

Primary strict summed Brier of which teammate of the killer first
damages Wavellite's top rival, or none, on Wavellite's eligible clocks.
Compare two-stage timing then fate against a single direct softmax.
Same spectator inputs for both. Base removes additional gun and step
features while preserving dimensionality. Past messages are only
possible cues. No future events are used in features.
"""

import time

import numpy as np
import torch
from gapfresh16 import rotate
from torch import nn
from torch.nn import functional as F
from variscitenet16 import DEVICE, OUT, REV, SEEDS, SPLITS, K, Race, Sequence, V, fit, load, make, task, tensor

MAIN = ("react", "direct", "base")
TEST = ("shift", "substitute", "steps", "guns", "joint", "static", "wrong", "still")


def path(s, key):
    return OUT / f"xenotimenet-{s}-{key}-local.npz"


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(z["i"])
    code = np.full((n, 10), 140)
    lag = np.full((n, 10), 129)
    shots = lag.copy()
    cues = np.zeros((n, 10, 2, 2), "f")
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, x, y, w, k, hp = events[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        gun = (x >= 0) & (w > 0)
        for kind, signal in enumerate([gun & (k == 2), (x >= 0) & (k == 3)]):
            valid = signal & (dt >= -48) & (dt < -16)
            cues[j, x[valid], (-dt[valid] - 17) // 16, kind] = 1
        fire = gun & (k == 2) & (dt > 0) & (dt <= 128)
        np.minimum.at(shots[j], x[fire], dt[fire])
        duel = gun & (y >= 0) & (x // 5 != y // 5)
        hit = duel & (k == 0) & (hp > 0) & (dt > 0) & (dt <= 128)
        if not hit.any():
            continue
        table = np.full(50, 129)
        np.minimum.at(table, x[hit] * 5 + y[hit] % 5, dt[hit])
        grid = np.concatenate([table.reshape(10, 5), table[REV].reshape(10, 5)], 1)
        lag[j] = grid.min(1)
        for r in np.flatnonzero((lag[j] < 129) & ((grid == lag[j, :, None]).sum(1) == 1)):
            pick = grid[r].argmin()
            u = lag[j, r]
            other = K[r * 5 + pick % 5]
            a, b = (r, other) if pick < 5 else (other, r)
            assert z["live"][j, a] and z["live"][j, b]
            death = (dt >= u) & (dt <= u + 128) & (k == 1)
            lost = death & (y == a)
            conv = death & (y == b) & duel
            ownkill = conv & (x == a)
            trade = ownkill.any() and (lost & duel).any() and dt[ownkill].min() < dt[lost].min()
            end = 6 if trade else 2 * int(conv.any()) + 2 * int(ownkill.any()) + int(lost.any())
            code[j, r] = 7 * (10 * int(u >= 32) + pick) + end
    z["reports"] = cues
    print("phase", np.bincount(code[z["active"][:, None] & z["live"]] // 70), flush=True)
    return dict(code=code, lag=lag, shots=shots)


def inputs(z, key):
    a, e, *rest = make(z, key)
    if "response" not in z:
        old, now = z["x"][:, 0], z["x"][:, 1]
        delta = old[:, K, :2] - old[:, V, :2]
        dist = np.linalg.norm(delta, axis=2)
        theta = np.arctan2(delta[:, :, 1], delta[:, :, 0])
        ang = [np.cos(np.deg2rad(s[:, V, 3]) - theta) for s in (old, now)]
        turn = ang[1] - ang[0]
        push = ((now[:, V, :2] - old[:, V, :2]) * delta).sum(2) / dist.clip(1) / 64
        hidden = 1 - z["geom"][:, 0, V, K, 3]
        z["response"] = np.stack([np.ones_like(turn), turn, turn * hidden, push.clip(-1, 1)], 2)
        z["audible"] = np.stack([np.exp(-dist / 1500), dist <= 1100], 2)
    src = z["reports"][:, :, int(key == "shift")]
    if key == "substitute":
        src = src[np.arange(len(src))[:, None], rotate(z["live"])]
    strength = src[:, K] * z["audible"]
    if key == "base":
        strength *= 0
    if key in ("steps", "guns"):
        strength[:, :, int(key == "guns")] = 0
    q = (strength[:, :, :, None] * z["response"][:, :, None]).reshape(len(src), 50, -1)
    feat = tensor(np.concatenate([q, q[:, REV]], 2).astype("f"))
    return a, torch.cat([e, feat], -1), *rest


class Reaction(Race):
    def __init__(self, n, da, de, dz, key):
        Sequence.__init__(self, n, da, de, dz, key)
        self.pairing = nn.Parameter(torch.randn(n, 32, 32, device=DEVICE) * 0.055)
        self.last = tensor(np.array([-0.95, -1.25, -2.0, -3.0, -1.3, -4.0, -2.6], "f"))

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        raw = (h @ self.pairing).view(n, m, 10, 5, 2, 2, 8).permute(0, 1, 2, 4, 5, 3, 6)
        start = (raw[..., 0] - 3.7).masked_fill(~op.view(n, m, 10, 1, 1, 5), -1.0e4)
        fate = raw[..., 1:] + self.last
        if self.key == "direct":
            return F.pad((start[..., None] + fate).flatten(3), (0, 1)).log_softmax(-1)
        if self.key == "joint":
            clock = F.pad(start.flatten(3), (0, 1)).log_softmax(-1)
        else:
            early, late = F.pad(start.flatten(-2), (0, 1)).log_softmax(-1).unbind(3)
            clock = torch.cat((early[..., :10], early[..., 10:] + late), -1)
        branch = clock[..., :20, None] + fate.log_softmax(-1).flatten(3, 5)
        return torch.cat([branch.flatten(-2), clock[..., 20:]], -1)


def run(models, tests, dest, model, build=inputs, make_task=task):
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
            assert pred.shape == (len(i), 1411) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :1410].reshape(-1, 10, 141)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :140].reshape(-1, 10, 2, 2, 5, 7).sum((2, 3, 5)).reshape(-1, 50)
            assert not edges[~(z["live"][i][:, V] & z["live"][i][:, K])].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Reaction)
