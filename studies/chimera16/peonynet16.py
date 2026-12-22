"""Peony. Predict the first opponent each living player kills with a gun
in ticks 1..192. Then restart the clock for counterfire from anyone else.
Allow two full seconds or round end. Split the personal kill at tick 64.
Name the first subsequent opposing gun HP source, with a delay at most
one second or longer, and record survival to this new endpoint. The
source need not be the final killer. No incoming hit splits into a full
window alive, a shorter window alive and death. Include a null class for
no kill. Tied enemies use lower slot. A death on the personal kill tick
counts, damage on that tick is outside the subsequent response window.

Chase normalizes target and time including null, then predicts the ending
against competing opponents. Direct uses one joint softmax. Flat removes
individual counterfire source scores while retaining eligibility. Primary
development comparison Chase against Direct for full summed Brier across
quiet teammates of a victim, averaging within each eligible clock.
"""

import time

import numpy as np
import torch
from dahliabank16 import K
from nectarnet16 import DEVICE, OUT, SEEDS, SPLITS, Sequence, fit, load, make, task, tensor
from nectarnet16 import targets as base
from torch import nn
from torch.nn import functional as F

MAIN = ("chase", "direct", "flat")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "swap", "lane", "wrong")


def path(s, key):
    return OUT / f"peonynet-{s}-{key}-local.npz"


def targets(z):
    t = base(z)
    n = len(z["i"])
    clock = t["lethal"].reshape(n, 10, 5)
    lag = clock.min(2)
    slot = clock.argmin(2)
    foe = slot + 5 * (np.arange(10) < 5)
    valid = lag <= 192
    deadline = np.minimum(lag + 128, z["remaining"][:, None])
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    answer = np.full((n, 10), 10)
    delay = np.full((n, 10), 129)
    death = np.full((n, 10), 321)
    for b in np.flatnonzero(valid.any(1)):
        _, tick, x, k, gun, kind, hp = events[lo[b] : hi[b]].T
        dt = tick - z["tick"][b]
        after = (dt > 0) & (k >= 0) & (dt <= deadline[b, k]) & valid[b, k]
        dies = after & (kind == 1)
        np.minimum.at(death[b], k[dies], dt[dies])
        hit = (
            after
            & (x >= 0)
            & (gun > 0)
            & (x // 5 != k // 5)
            & (kind == 0)
            & (hp > 0)
            & (dt > lag[b, k])
            & (x != foe[b, k])
        )
        if hit.any():
            when = dt[hit] - lag[b, k[hit]]
            np.minimum.at(delay[b], k[hit], when)
            earlier = hit & (dt - lag[b, k] == delay[b, k])
            np.minimum.at(answer[b], k[earlier], x[earlier])
    dead = death <= 320
    short = deadline - lag < 128
    follow = answer < 10
    state = np.where(follow, 4 * (answer % 5) + 2 * (delay > 64) + dead, np.where(dead, 22, 20 + short.astype(int)))
    code = np.where(valid, (slot * 2 + (lag >= 64)) * 23 + state, 230)
    i, j = np.where(valid & z["active"][:, None])
    assert z["live"][i, j].all() and z["live"][i, foe[i, j]].all()
    assert (deadline[i, j] >= lag[i, j]).all() and (death[i, j] >= lag[i, j]).all()
    u, v = np.where(follow & z["active"][:, None])
    assert z["live"][u, answer[u, v]].all()
    assert (answer[u, v] != foe[u, v]).all()
    print("paths", len(i), len(u), dead[i, j].sum(), short[i, j].sum(), np.bincount(state[i, j]), flush=True)
    t.update(
        code=code, mark=foe, lag=lag, valid=valid, answer=answer, delay=delay, death=death, short=short, state=state
    )
    return t


class Chase(Sequence):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.paths = nn.Parameter(torch.randn(n, 32, 24, device=DEVICE) * 0.06)
        self.time_shift = nn.Parameter(torch.zeros(n, 1, 1, 1, 2, device=DEVICE))
        self.same = torch.eye(5, device=DEVICE, dtype=torch.bool).view(1, 1, 1, 5, 1, 5, 1)
        self.counter = tensor(np.array([-3.9, -3.4, -4.4, -4.1], "f"))
        self.silent = tensor(np.array([0.0, -1.1, -4.4], "f"))

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        raw = (h @ self.paths).view(n, m, 10, 5, 24)
        legal = op.view(n, m, 10, 5)
        contact = (raw[..., :2] + 4 * self.time_shift - 4.3).masked_fill(~legal[..., None], -1.0e4)
        clear = raw[..., 2:8].unflatten(-1, (2, 3)) + self.silent
        target = raw[..., 8:16].unflatten(-1, (2, 4))
        other = raw[..., 16:].unflatten(-1, (2, 4)).transpose(3, 4)
        danger = target[..., None, :] + other.unsqueeze(3) * (self.key != "flat") + self.counter
        danger = danger.masked_fill(self.same | ~legal[:, :, :, None, None, :, None], -1.0e4)
        fate = torch.cat([danger.flatten(-2), clear], -1)
        if self.key == "direct":
            return F.pad((contact[..., None] + fate - 0.5).flatten(-3), (0, 1)).log_softmax(-1)
        first = F.pad(contact.flatten(-2), (0, 1)).log_softmax(-1)
        joint = first[..., :10, None] + fate.log_softmax(-1).flatten(-3, -2)
        return torch.cat([joint.flatten(-2), first[..., 10:]], -1)

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]

        def pair(w, k):
            q = (h @ w).view(n, m, 50, k).masked_fill(~op[..., None], -1.0e4)
            return F.pad(q.view(n, m, 10, 5, k).transpose(-2, -1).flatten(-2) - 4.5, (0, 1))

        law = self.event(h, a, live, op)
        return law, pair(self.events, 8), pair(self.source, 2), core[1], None, core[2]


def run(models, tests, dest, model, build=make, make_task=task):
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
            assert pred.shape == (len(i), 2311) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :2310].reshape(-1, 10, 231)
            np.testing.assert_allclose(p.sum(2), z["live"][i], atol=2.0e-6)
            edges = p[:, :, :230].reshape(-1, 50, 46).sum(2)
            assert not edges[~z["live"][i][:, K]].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Chase)
