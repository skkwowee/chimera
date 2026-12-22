"""Jasmine. Can the first player to deal damage explain the final kill?

At the same gun-kill clock as Credit, predict the victim's first
incoming opposing gun hit during the forecast window among those
who die. For each candidate first attacker, allow that player to
retain the kill. Enforce that the lethal hit cannot precede the
first incoming hit's time bin if both are known. Learn all death
and incoming source distributions jointly. Integrate over first
attackers for prediction. Side uses the same supervision with no
conditioning on that damage. Primary strict summed Brier over the
same 353 outcomes as Credit. Development only.
"""

import time

import numpy as np
import torch
from dahliabank16 import K
from heathernet16 import DEVICE, OUT, SEEDS, SPLITS, STATES, Losses, fit, load, tensor
from jasminenet16 import Credit, make
from jasminenet16 import target as original
from torch import nn
from torch.nn import functional as F

MAIN = ("route", "side")
TEST = ()


def path(s, key):
    return OUT / f"jasminepath-{s}-{key}-local.npz"


def target(z, v):
    y, act, hit = original(z, v)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    lag = np.full((*z["live"].shape, 5), 129)
    for n, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, amt = ev[a:b].T
        dt = tick - z["tick"][n]
        good = (kind == 0) & (gun > 0) & (amt > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (dt > 0) & (dt <= 128)
        np.minimum.at(lag[n], (j[good], i[good] % 5), dt[good])
    first = lag.min(2)
    single = (lag == first[..., None]).sum(2) == 1
    tag = np.where(single, lag.argmin(2) + 5 * (first > 64), 10)
    assert not ((tag >= 5) & (tag < 10) & (hit[:, 1:].cpu().numpy() < 5)).any()
    return y, act, torch.cat([hit, tensor(tag)], 1)


class Path(Credit):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.gunshot = nn.Parameter(torch.randn(n, 32, 2, device=DEVICE) * 0.06)
        # Timing of first row and lethal column (two bins and unknown).
        self.timing = nn.Parameter(torch.zeros(n, 1, 1, 1, 3, 3, device=DEVICE))
        self.retention = nn.Parameter(torch.zeros(n, 1, 1, 1, 3, 3, device=DEVICE))
        self.bins = tensor(np.arange(11) // 5)
        self.equal = tensor(np.eye(5)[np.arange(11)[:, None] % 5, np.arange(11) % 5].astype("f"))
        self.equal[-1] = 0
        self.equal[:, -1] = 0
        self.init_time = tensor(np.array([[0, -0.5, -1], [-1.0e4, 0.25, -1], [0, 0, 2]], "f"))
        self.init_hold = tensor(np.array([[4, 1, 0], [0, 3, 0], [0, 0, 0]], "f"))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        chance = self.energies(h, a, live, op)

        def edge(weight, t):
            v = (h @ weight).view(n, m, 50, t * 2).masked_fill(~op[..., None], -1.0e4)
            return v.view(n, m, 10, 5, t, 2).permute(0, 1, 2, 4, 5, 3).flatten(-3)

        first = F.pad(edge(self.events, 4) - 4.8, (0, 1))
        gun = F.pad(edge(self.gun, 1) - 4.1, (0, 1))
        fate = core[1][..., :5] + self.init
        aux = chance, first, gun, fate, core[1][..., 5:8], core[2]
        raw = (h @ self.score).view(n, m, 10, 1, 5, 6)
        base, coef, context = raw.chunk(3, dim=-1)
        logit = (base + 2.7).masked_fill(~op.view(n, m, 10, 1, 5, 1), -1.0e4)
        raw = (h @ self.gunshot).reshape(n, m, 10, 1, 5, 2).masked_fill(~op.view(n, m, 10, 1, 5, 1), -1.0e4)
        shot = F.pad(raw.transpose(-1, -2).flatten(-2) + 2.4, (0, 1))
        return (aux, logit, coef + self.shift * 9, context), shot

    def conditional(self):
        def expand(q):
            return q.index_select(-1, self.bins).index_select(-2, self.bins)

        return expand(7 * self.timing + self.init_time) + self.equal * expand(7 * self.retention + self.init_hold)

    def loss(self, out, y, actor, hit, live, op):
        base, shot = out
        code = hit[..., 0]
        n, m = live.shape[:2]
        dead = self.subsets.T[code]
        lost = dead.reshape(n, m, 2, 5).index_select(2, self.other).unsqueeze(3)
        last = self.assign(base, lost)
        effect = self.conditional()
        prior = hit[..., 11:]
        source = hit[..., 1:11]
        hit_index = prior[..., None, None, None].expand(-1, -1, -1, 1, 1, 11)
        boost = effect.expand(n, m, 10, 1, 11, 11).gather(-2, hit_index).squeeze(-2)
        logits = last + boost * (self.key == "route")

        def ce(x, v):
            return -x.squeeze(3).log_softmax(-1).gather(-1, v[..., None]).squeeze(-1)

        main = Losses.loss(self, base[0], y, actor, code, live, op)
        return main + ((ce(shot, prior) + ce(logits, source)) * dead).sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        base, shot = out
        if self.key == "side":
            return super().predict(base, offset, live, op)
        n, m = live.shape[:2]
        death = base[0][0].softmax(-1)
        mat = death.reshape(n, m, 32, 32)
        prob = torch.cat([self.bits.T @ mat, self.bits.T @ mat.transpose(-2, -1)], 2)
        logits = self.assign(base, self.bits)
        who = (shot.softmax(-1)[..., None] * (logits.unsqueeze(-2) + self.conditional()).softmax(-1)).sum(-2)
        return torch.cat([death, (prob[..., None] * who).flatten(2), base[0][-1].sigmoid()[..., None]], 2)


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    labels = target(z, v)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = make(z, key)
            p = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=Path) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert p.shape == (len(i), 4545) and np.isfinite(p).all() and p.min() >= 0
            law = p[:, :1024]
            joint = p[:, 1024:-1].reshape(-1, 10, 32, 11)
            np.testing.assert_allclose(law.sum(1), 1, atol=2.0e-6)
            np.testing.assert_allclose(joint.sum((2, 3)), law @ STATES, atol=2.0e-6)
            assert not joint[~z["live"][i]].any()
            inactive = ~z["live"][i][:, K].reshape(-1, 10, 5)
            assert not joint[:, :, :, :10].reshape(-1, 10, 32, 2, 5).sum((2, 3))[inactive].any()
            np.savez(path(s, key), kills=z["kills"][i], idx=i, pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
