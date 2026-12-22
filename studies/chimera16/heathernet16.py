"""Heather. A joint law over the next two seconds of casualties.

At each active Gentian kill, give every subset of live players a score
and exactly normalize over all possible endings. Train with the actual
subset of deaths by +128, all causes. Ten binary slots give 1024
configurations, including the empty set. Already fallen players cannot
die again. All models share auxiliary individual contact timing, lethal
role, survival and trade tasks. No future event enters the features.
Strict primary summed Brier over loss subsets, Graph vs Independent.
Use one equal weight per clock. Compare also with decorrelation at the
same held marginals. All data are development.

Independent adds unary scores. Counts also learns a two-sided loss
count table. Graph includes this table plus pair terms. For an opposing
pair the model sees both directions of their matchup. Teammate terms
use learned overlap on the same opponents. Pair energies are bounded.
Training optimizes joint log loss plus the same auxiliary targets.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from gentiannet16 import DEVICE, OUT, REV, SEEDS, SPLITS, Exchange, fit, inputs, load, tensor
from gentianprice16 import STATES
from torch import nn
from torch.nn import functional as F

MAIN = ("graph", "independent", "counts")
TEST = ("enemy", "ally", "peer", "quiet", "still", "swap", "delayed", "teamcue", "local")
WEIGHTS = 1 << np.arange(9, -1, -1)
A, B = np.triu_indices(10, 1)
SAME = A // 5 == B // 5
OPP = 5 * A + B % 5
COUNTS = STATES.reshape(-1, 2, 5).sum(2).astype(int)
CODE = COUNTS[:, 0] * 6 + COUNTS[:, 1]


def path(s, key):
    return OUT / f"heathernet-{s}-{key}-local.npz"


class Losses(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def w(i, j, sd=0.06):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * sd)

        self.enemy = w(32, 1, 0.03)
        self.focus = w(32, 3, 0.08)
        self.fall = w(24, 1)
        self.gun = w(32, 2)
        self.co = nn.Parameter(torch.zeros(n, 1, 1, 3, device=DEVICE))
        self.count = nn.Parameter(torch.zeros(n, 1, 36, device=DEVICE))
        self.left = tensor(A)
        self.right = tensor(B)
        self.opp = tensor(OPP)
        self.same = tensor(SAME)
        self.rev = tensor(REV)
        self.subsets = tensor(STATES.T.copy().astype("f"))
        self.pairs = tensor((STATES[:, A] * STATES[:, B]).T.copy().astype("f"))
        self.code = tensor(CODE)
        self.init = tensor(np.array([0.0, -2.6, -2.7, -5.0, -5.0], "f"))

    def energies(self, h, a, live, op):
        n, m = live.shape[:2]
        unit = (a @ self.fall).view(n, m, 10) - 2.65
        unit = unit.masked_fill(~live, -1.0e4)
        score = unit @ self.subsets
        # Keep shared count effects weak and exclude them for Independent.
        tab = self.count.index_select(-1, self.code)
        score = score + tab * (0 if self.key == "independent" else 6.0)
        if self.key in ("independent", "counts"):
            return score
        # Same opponent indexing within one team is aligned.
        focus = (h @ self.focus).view(n, m, 50, 3)
        focus = (focus - 1.5).sigmoid() * op[..., None]
        focus = focus.view(n, m, 10, 5, 3)
        prod = focus.index_select(2, self.left) * focus.index_select(2, self.right)
        support = (prod.sum(3) * self.co).sum(-1) * 8
        e = (h @ self.enemy).view(n, m, 50)
        edge = (e + e.index_select(2, self.rev)) * 0.5
        edge = edge.index_select(2, self.opp)
        terms = torch.where(self.same, support * (self.key != "enemy"), edge * (self.key != "ally"))
        return score + (1.6 * torch.tanh(terms)) @ self.pairs

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        chance = self.energies(h, a, live, op)

        def edge(weight, t):
            v = (h @ weight).view(n, m, 50, t * 2).masked_fill(~op[..., None], -1e4)
            return v.view(n, m, 10, 5, t, 2).permute(0, 1, 2, 4, 5, 3).flatten(-3)

        first = F.pad(edge(self.events, 4) - 4.8, (0, 1))
        gun = F.pad(edge(self.gun, 1) - 4.1, (0, 1))
        fate = core[1][..., :5] + self.init
        return chance, first, gun, fate, core[1][..., 5:8], core[2]

    def loss(self, out, y, actor, hit, live, op):
        chance, first, gun, fate, fire, win = out

        def ce(v, label):
            return -v.log_softmax(-1).gather(-1, label[..., None]).squeeze(-1)

        hp, end, role, shot = actor.unbind(-1)
        action = 0.52 * ce(first, hp) + 0.42 * ce(gun, role) + 0.3 * ce(fate, end) + 0.24 * ce(fire, shot)
        value = F.binary_cross_entropy_with_logits(win, y.float(), reduction="none")
        return (ce(chance, hit) + (action * live).sum(2) + 0.38 * value).mean(1).sum()

    def predict(self, out, offset, live, op):
        chance, first, gun, fate, fire, win = out
        state = torch.cat([gun.softmax(-1), fate.softmax(-1)], -1) * live[..., None]
        return torch.cat([chance.softmax(-1), state.flatten(2), win.sigmoid()[..., None]], -1)


def target(z, v):
    y = tensor(z["frame"].win.to_numpy(int, copy=True))
    actor = tensor(np.stack([v[k] for k in ("choice", "fate", "role", "first")], -1))
    death = z["live"] & (z["lost"] <= 128)
    code = death @ WEIGHTS
    np.testing.assert_array_equal(STATES[code], death)
    return y, actor, tensor(code)


def run(models, tests, model, destination, make):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    labels = target(z, v)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = make(z, key)
            p = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            idx = np.flatnonzero(te.any(0))
            assert p.shape == (len(idx), 1185) and np.isfinite(p).all() and p.min() >= 0
            law = p[:, :1024]
            np.testing.assert_allclose(law.sum(1), 1, atol=2.0e-6)
            assert not (law @ STATES)[~z["live"][idx]].any()
            np.savez(destination(s, key), kills=z["kills"][idx], idx=idx, pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, Losses, path, inputs)
