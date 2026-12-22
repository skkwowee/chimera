"""Gentian. Separate the first contact clock from who hits whom.

Forecast at each active gun kill using both teams, past poses and
possible sight and sound cues. Each living player's first opposing
firearm HP exchange in 1..128 ticks gets a half-second bin, a direction
and an opponent. Multiple roles tied for first on one tick share the
null with no contact. Predict a gun kill, survival or subsequent trade
by the common deadline given the contact bin and direction. Integrate
over all nine paths for the fate estimate. Every outcome is a label.

Strict primary is Hazard vs Direct summed Brier on 41 states averaged
over nonkiller actors per active pause. Both have the same encoder,
conditional fate and other tasks. Direct uses one softmax over events
plus null. Hazard uses four conditional contact hazards and separate
opponent and direction probabilities per time. Categorical uses a
softmax clock instead. Parallel drops dependence of fate on contact.
Development only. A first hit need not be a kill or cause a win.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from dahliabank16 import REV, K, V
from elderberrynet16 import load as source
from foxglovenet16 import DEVICE, OUT, SEEDS, SPLITS, Exchange, fit, inputs, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("hazard", "direct", "parallel")
TEST = ("categorical", "delayed", "peer", "teamcue", "quiet", "still", "swap", "local", "counts", "nobearing")


def path(s, key):
    return OUT / f"gentiannet-{s}-{key}-local.npz"


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["r"])
    hp, gun = np.full((2, n, 50), 129, dtype=int)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for b, (a, k) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, weapon, kind, loss = ev[a:k].T
        lag = tick - z["tick"][b]
        valid = (lag > 0) & (lag <= 128) & (weapon > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        edge = i * 5 + j % 5
        for block, flag in ((hp, (kind == 0) & (loss > 0)), (gun, kind == 1)):
            use = flag & valid
            np.minimum.at(block[b], edge[use], lag[use])

    def parse(x):
        # Front five dealt, back five received, each in opponent order.
        p = np.concatenate([a.reshape(n, 10, 5) for a in (x, x[:, REV])], 2)
        dt = p.min(2)
        tag = np.where((p == dt[..., None]).sum(2) == 1, p.argmin(2), 10)
        code = np.where(tag < 10, 10 * ((dt - 1) // 32) + tag, 40)
        return dt, tag, code

    lag, tag, choice = parse(hp)
    dt, role, lethal = parse(gun)
    np.testing.assert_array_equal(lag, z["first"])
    np.testing.assert_array_equal(gun.reshape(n, 10, 5).min(2), z["frag"])
    valid = z["active"][:, None] & z["live"][:, V] & z["live"][:, K]
    for x in (hp, gun):
        assert not ((x <= 128) & z["active"][:, None] & ~valid).any()
    lost = z["lost"]
    fall = gun[:, REV].reshape(n, 10, 5)
    reply = fall.argmin(2) + 5 * (1 - np.arange(10) // 5)
    surv = np.take_along_axis(lost, reply, axis=1) > lost
    killed = z["frag"] <= 128
    dead = lost <= 128
    traded = killed & dead & (lost > z["frag"]) & (fall.min(2) == lost) & surv
    fate = np.select([traded, killed & dead, killed, dead], [4, 3, 2, 1], default=0)
    return dict(lag=lag, tag=tag, choice=choice, dt=dt, role=role, lethal=lethal, fate=fate)


def load():
    z, v = source()
    v.update(labels(z))
    return z, v


class Contact(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def w(i, j):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * 0.07)

        self.clock = w(24, 4)
        self.fate = w(24, 5)
        self.lethal = w(32, 2)
        self.shift = nn.Parameter(torch.zeros(n, 1, 1, 9, 5, device=DEVICE))
        self.initial = tensor(np.array([0.0, -2.6, -2.7, -5.0, -5.0], "f"))

    def timing(self, x):
        if self.key == "categorical":
            return F.pad(x, (0, 1)).log_softmax(-1)
        # Product of survival on all earlier bins, then this hazard.
        surv = F.pad(F.logsigmoid(-x).cumsum(-1), (1, 0))
        return surv + F.pad(F.logsigmoid(x), (0, 1))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]

        def edges(weight, t):
            v = (h @ weight).view(n, m, 50, t * 2).masked_fill(~op[..., None], -1e4)
            return v.view(n, m, 10, 5, t, 2).permute(0, 1, 2, 4, 5, 3).flatten(-2)

        pair = edges(self.events, 4)
        if self.key == "direct":
            law = F.pad(pair.flatten(-2) - 4.8, (0, 1)).log_softmax(-1)
        else:
            clock = self.timing((a @ self.clock).view(n, m, 10, 4) - 2.9)
            joint = clock[..., :4, None] + pair.log_softmax(-1)
            law = torch.cat([joint.flatten(-2), clock[..., 4:]], -1)
        lethal = F.pad(edges(self.lethal, 1).squeeze(-2) - 4.1, (0, 1)).log_softmax(-1)
        fate = (a @ self.fate).view(n, m, 10, 1, 5) + self.initial
        ending = (fate + self.shift * (0 if self.key == "parallel" else 11)).log_softmax(-1)
        return law, ending, lethal, core[1], core[2]

    def loss(self, out, y, actor, hit, live, op):
        law, ending, lethal, unit, win = out
        choice, fate, role, first = actor.unbind(-1)

        def nll(q, k):
            return -q.gather(-1, k[..., None]).squeeze(-1)

        val = ending.gather(-2, (choice // 5)[..., None, None].expand(*choice.shape, 1, 5)).squeeze(-2)
        personal = (
            nll(law, choice)
            + 0.65 * nll(val, fate)
            + 0.5 * nll(lethal, role)
            + 0.3 * nll(unit[..., :3].log_softmax(-1), first)
        )
        value = F.binary_cross_entropy_with_logits(win, y.float(), reduction="none")
        return ((personal * live).sum(2) + 0.35 * value).mean(1).sum()

    def predict(self, out, offset, live, op):
        law, ending, lethal, unit, win = out
        p = law.exp()
        mass = torch.cat([p[..., :40].unflatten(-1, (8, 5)).sum(-1), p[..., 40:]], -1)
        joint = mass[..., None] * ending.exp()
        data = torch.cat([p, joint.flatten(-2), lethal.exp(), unit[..., :3].softmax(-1)], -1)
        return torch.cat([(data * live[..., None]).flatten(2), win.sigmoid()[..., None]], -1)


def run(models, tests, model, destination, make, more=None, width=1001):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    y = tensor(z["frame"].win.to_numpy(int, copy=True))
    actor = tensor(np.stack([v[k] for k in ("choice", "fate", "role", "first")], -1))
    outcome = tensor(np.stack([z[k] <= 128 for k in ("first", "frag", "lost")], -1))
    if more is not None:
        actor = torch.cat([actor, tensor(more(z, v))], -1)
    target = y, actor, outcome
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = make(z, key)
            p = (
                torch.stack([fit(args, target, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            idx = np.flatnonzero(te.any(0))
            assert p.shape == (len(idx), width) and np.isfinite(p).all() and p.min() >= 0
            q = p[:, :1000].reshape(-1, 10, 100)
            assert not q[~z["live"][idx]].any()
            for l, h in ((0, 41), (41, 86), (86, 97), (97, 100)):
                np.testing.assert_allclose(q[:, :, l:h].sum(-1), z["live"][idx], atol=2e-6)
            np.savez(destination(s, key), kills=z["kills"][idx], idx=idx, pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, Contact, path, inputs)
