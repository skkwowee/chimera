"""Nectar. When will each player first fire and what follows?

Development only. At active gun kills, forecast the next three
seconds of every live player's activity, cut off at round end.
First personal firearm discharge at 1..15, 16..31, 32..63, 64..127
or 128..192 ticks. Within that horizon take the first opponent
uniquely damaged by that shooter. The two timestamps are recorded separately, including one HP event
logged before discharge. Cross who finishes that opponent (self, teammate,
neither) with whether the shooter survives to +192 or round end.
A tie for first damage is counted with no unique enemy HP.
No shot is a single class. The first bin can include continuing fire.

Chain predicts the shot window, opposing target given that window,
then fate. Parallel drops shot timing from target and fate, keeping
the same loss. Direct scores the 156 outcomes with one softmax.
Primary strict summed Brier over 156 classes for players on the
victim's team who had no gunfire or opposing gun HP exchange for
32 ticks through the kill. Equal weight per eligible pause.
"""

import time

import numpy as np
import torch
from dahliabank16 import K
from gentiannet16 import DEVICE, OUT, SEEDS, SPLITS, Exchange, fit, load, tensor
from irisnet16 import make
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "parallel", "direct")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "swap", "wrong", "lane")
ENDS = np.array([16, 32, 64, 128, 193])


def path(s, key):
    return OUT / f"nectarnet-{s}-{key}-local.npz"


def targets(z):
    n = len(z["i"])
    live = z["live"]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    first, dead = np.full((2, n, 10), 193, int)
    hurt, lethal = np.full((2, n, 50), 193, int)
    prior = np.zeros((n, 10, 3), bool)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, w, kind, hp = ev[l:h].T
        dt = tick - z["tick"][b]
        future = (dt > 0) & (dt <= 192)
        old = (dt > -32) & (dt <= 0)
        gun = (i >= 0) & (w > 0)
        duel = gun & (j >= 0) & (i // 5 != j // 5)
        edges = i * 5 + j % 5
        fire = gun & (kind == 2)
        hit = duel & (kind == 0) & (hp > 0)
        kill = (kind == 1) & (j >= 0)
        prior[b, i[fire & old], 0] = True
        prior[b, i[hit & old], 1] = True
        prior[b, j[hit & old], 2] = True
        for block, idx, flag in ((first, i, fire), (dead, j, kill), (hurt, edges, hit), (lethal, edges, kill & duel)):
            use = flag & future
            np.minimum.at(block[b], idx[use], dt[use])
    dmg = hurt.reshape(n, 10, 5)
    dt = dmg.min(-1)
    unique = (dmg == dt[:, :, None]).sum(2) == 1
    slot = dmg.argmin(-1)
    row = np.arange(n)[:, None]
    shooter = np.arange(10)
    foe = slot + 5 * (shooter < 5)
    active = z["active"][:, None] & live
    mismatch = active & unique & (first > dt)
    print("HP before shot", mismatch.sum(), (active & unique).sum(), flush=True)
    assert not (active & unique & ~live[row, foe]).any()
    own = lethal[row, 5 * shooter + slot] < 193
    side = lethal.reshape(n, 2, 5, 5).min(2)
    friendly = side[row, shooter // 5, slot] < 193
    status = 2 * np.where(own, 2, friendly.astype(int)) + (dead <= 192)
    phase = np.searchsorted(ENDS, first, side="right")
    target = np.where(unique, slot * 6 + status, 30)
    code = np.where(phase < 5, phase * 31 + target, 155)
    assert not (active & unique & (first >= 193)).any()
    assert (dead.clip(max=129)[active] == z["lost"][active]).all()
    print("events", np.bincount(phase[active]), np.bincount(status[active & unique]), flush=True)
    return dict(
        code=code,
        phase=phase,
        first=first,
        dead=dead,
        dt=dt,
        unique=unique,
        foe=foe,
        status=status,
        prior=prior,
        hurt=hurt,
        lethal=lethal,
    )


def task(z, v, t):
    return (
        tensor(z["frame"].win.to_numpy(int, copy=True)),
        tensor(np.stack([v[k] for k in ("choice", "fate", "role", "first")], 2)),
        tensor(t["code"]),
    )


class Sequence(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def w(i, j):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * 0.07)

        self.clock = w(24, 5)
        self.role = w(32, 7)
        self.mod = w(32, 5)
        self.source = w(32, 2)
        self.when = nn.Parameter(torch.zeros(n, 1, 1, 5, 1, 7, device=DEVICE))
        self.clock_bias = nn.Parameter(torch.zeros(n, 1, 1, 5, device=DEVICE))
        self.fate_prior = tensor(np.array([0.0, -2.6, -2.7, -5.0, -5.0], "f"))
        self.role_prior = tensor(np.array([-2.65, 0.0, -1.0, -1.4, -3.0, 0.65, -1.4], "f"))

    def timing(self, clock, a):
        return clock.log_softmax(-1), None

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        clock = F.pad((a @ self.clock).view(n, m, 10, 5) + 4 * self.clock_bias - 2.25, (0, 1))
        contact = (h @ self.role).view(n, m, 10, 1, 5, 7) + self.role_prior
        change = (h @ self.mod).view(n, m, 10, 5, 5).transpose(-1, -2)
        change = F.pad(change[..., None], (0, 6)) + 5 * self.when
        raw = contact + change * (self.key != "parallel")
        hit = raw[..., 0].masked_fill(~op.view(n, m, 10, 1, 5), -1.0e4)
        fate = raw[..., 1:]
        detail = None
        if self.key == "direct":
            paths = F.pad((hit[..., None] + fate - 1.3).flatten(-2), (0, 1)) + clock[..., :5, None]
            law = F.pad(paths.flatten(-2), (0, 1)).log_softmax(-1)
        else:
            start, detail = self.timing(clock, a)
            victim = F.pad(hit, (0, 1)).log_softmax(-1)
            branch = fate.log_softmax(-1) + victim[..., :5, None]
            paths = torch.cat([branch.flatten(-2), victim[..., 5:]], -1) + start[..., :5, None]
            law = torch.cat([paths.flatten(-2), start[..., 5:]], -1)

        def pair(w, k):
            q = (h @ w).view(n, m, 50, k).masked_fill(~op[..., None], -1.0e4)
            return F.pad(q.view(n, m, 10, 5, k).transpose(-2, -1).flatten(-2) - 4.5, (0, 1))

        return law, pair(self.events, 8), pair(self.source, 2), core[1], detail, core[2]

    def loss(self, out, y, actor, hit, live, op):
        law, hp, gun, unit, _, value = out

        def ce(q, k):
            return -q.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        touch, end, role, shot = actor.unbind(-1)
        aux = (
            0.52 * ce(hp, touch)
            + 0.42 * ce(gun, role)
            + 0.3 * ce(unit[..., :5] + self.fate_prior, end)
            + 0.24 * ce(unit[..., 5:8], shot)
        )
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return (((aux - law.gather(-1, hit[..., None]).squeeze(-1)) * live).sum(2) + 0.38 * win).mean(1).sum()

    def predict(self, out, offset, live, op):
        return torch.cat([(out[0].exp() * live[..., None]).flatten(2), out[-1].sigmoid()[..., None]], -1)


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
            assert pred.shape == (len(i), 1561) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :1560].reshape(-1, 10, 156)
            np.testing.assert_allclose(p.sum(2), z["live"][i], atol=2.0e-6)
            edges = (
                p[:, :, :155].reshape(-1, 10, 5, 31)[:, :, :, :30].reshape(-1, 10, 5, 5, 6).sum((2, 4)).reshape(-1, 50)
            )
            assert not edges[~z["live"][i][:, K]].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Sequence)
