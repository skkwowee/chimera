"""Jasmine. Who trades the killer, and who is left to play the round?

All 10,255 active gun kills in development. Learn the joint law of
casualties across the ten slots and, for each victim, the identity
and timing of their opposing gun killer given that victim dies and
the set of opposing casualties. Estimate the conditional probabilities
for all 32 possible opposing sets, then integrate them against the
distribution of deaths at prediction time. No future input. Includes
shooters who already scored another kill inside the window. Unknown
covers other causes and ambiguous shooters.

Primary strict summed Brier for the original killer surviving, or
dying to a given shooter and time bin (or unknown) crossed with the
32 opposing survival patterns. Credit versus Parallel, which has no
conditional association between the shooter and the loss set beyond
the victim's death. All models also train the same joint deaths and
contact, role, fate, firing and round targets. Activity inputs at the
kill include both teams and approximations to sight and sound.
"""

import time

import numpy as np
import torch
from dahliabank16 import K
from heathernet16 import DEVICE, OUT, SEEDS, SPLITS, STATES, Losses, fit, load, tensor
from heathernet16 import target as core
from irisnet16 import make
from torch import nn
from torch.nn import functional as F

MAIN = ("credit", "parallel")
TEST = ("constant", "untimed", "lane", "back", "wrong", "quiet", "peer", "delayed", "still", "swap")
BITS = STATES[:32, 5:]


def path(s, key):
    return OUT / f"jasminenet-{s}-{key}-local.npz"


def shooter(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    tag = np.full_like(z["lost"], 10)
    for n, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, _ = ev[a:b].T
        dt = tick - z["tick"][n]
        valid = (kind == 1) & (gun > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (dt > 0) & (dt <= 128)
        valid &= dt == z["lost"][n, j.clip(0, 9)]
        for v in np.unique(j[valid]):
            killers = np.unique(i[valid & (j == v)])
            if len(killers) == 1:
                k = killers[0]
                tag[n, v] = k % 5 + 5 * (z["lost"][n, v] > 64)
    live = z["live"]
    known = (tag < 10) & z["active"][:, None]
    a, v = np.where(known)
    k = tag[a, v] % 5 + (1 - v // 5) * 5
    assert live[a, v].all() and live[a, k].all()
    assert (z["lost"][a, k] >= z["lost"][a, v]).all()
    return tag


def target(z, v):
    y, act, code = core(z, v)
    return y, act, torch.cat([code[:, None], tensor(shooter(z))], 1)


class Credit(Losses):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.score = nn.Parameter(torch.randn(n, 32, 6, device=DEVICE) * 0.06)
        self.shift = nn.Parameter(torch.zeros(n, 1, 1, 1, 1, 2, device=DEVICE))
        self.bits = tensor(BITS.astype("f"))
        self.other = tensor((np.arange(10) < 5).astype(int))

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
        if self.key == "constant":
            coef, context = 0 * coef, 0 * context
        coef = coef + self.shift * 9
        if self.key == "untimed":
            coef = coef.mean(-1, keepdim=True)
            context = context.mean(-1, keepdim=True)
        if self.key == "parallel":
            coef, context = 0 * coef, 0 * context
        return aux, logit, coef, context

    def assign(self, out, fallen):
        _, base, coef, context = out
        own = fallen[..., None]
        others = own.sum(-2, keepdim=True) - own
        v = base + own * coef + others * context
        return F.pad(v.transpose(-2, -1).flatten(-2), (0, 1))

    def loss(self, out, y, actor, hit, live, op):
        code = hit[..., 0]
        aux = super().loss(out[0], y, actor, code, live, op)
        n, m = live.shape[:2]
        dead = self.subsets.T[code]
        lost = dead.reshape(n, m, 2, 5).index_select(2, self.other).unsqueeze(3)
        q = self.assign(out, lost).squeeze(3).log_softmax(-1)
        ce = -q.gather(-1, hit[..., 1:, None]).squeeze(-1)
        return aux + (ce * dead).sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        n, m = live.shape[:2]
        death = out[0][0].softmax(-1)
        mat = death.reshape(n, m, 32, 32)
        left = self.bits.T @ mat
        right = self.bits.T @ mat.transpose(-2, -1)
        prob = torch.cat([left, right], 2)
        who = self.assign(out, self.bits).softmax(-1)
        joint = prob[..., None] * who
        return torch.cat([death, joint.flatten(2), out[0][-1].sigmoid()[..., None]], 2)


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
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=Credit) for seed in SEEDS])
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
