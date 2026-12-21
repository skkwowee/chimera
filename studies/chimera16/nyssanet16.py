"""Nyssa. Who is at risk from more than one player?

Fixed primary. Compare Full with Top on strict five-second all-cause
death Brier, averaging over living players at each development pause.
Top sees each player's strongest estimated challenge in either direction.
Full adds other challenges, cross angles and teammate support. Both have
the same 50 opposing pairs in the Meranti network. Condition second
victim on the first casualty's time and side. Score second casualty
through five seconds only when first through three. Early-end and no
second remain explicit outcomes. The first player cannot die twice.
Estimate remaining mortality among players outside these two positions.
Held per-slot death mass equals first plus second plus residual weighted
by the probability of neither. True sequence positions only enter losses.

All networks also train a direct second head and a direct death head.
Direct drops second conditional and residual losses. Parallel also
uses Meranti's split direct balance head in place of the trade tree.
The two sequence heads do not constrain each other's predictions.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK, K, V
from kauribank16 import FILE as KAURI
from kaurinet16 import features
from merantibank16 import FILE
from merantinet16 import Balance, rates
from nyssabank16 import FILE as NYSSA
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("full", "top", "direct")
EXTRA = ("gun", "step", "old", "no_angles", "no_help")
TEST = EXTRA + ("parallel", "none", "incoming", "peer", "reverse", "static", "team", "wrong", "silent", "stale", "flat")
STEPS = 132
BATCH = 48


def path(s, key):
    return OUT / f"nyssanet-{s}-{key}-local.npz"


def design(t, g, h, key):
    x, e = features(t, g, key)
    aux = h[{"stale": "old", "reverse": "reverse", "static": "static"}.get(key, "now")].copy()
    if key == "top":
        aux.reshape(len(x), 10, 2, 16)[..., 4:] = 0
    if key == "no_angles":
        aux.reshape(len(x), 10, 2, 16)[..., [7, 9, 10, 12, 14]] = 0
    if key == "no_help":
        aux.reshape(len(x), 10, 2, 16)[..., 11:15] = 0
    if key == "none":
        aux[:] = 0
    if key == "incoming":
        aux[..., 16:] = 0
    if key == "peer":
        aux = aux[np.arange(len(x))[:, None], t["peer"]]
    return torch.cat([x, tensor(aux)], -1), e


class Chain(Balance):
    def __init__(self, n, key, prior):
        super().__init__(n, "split_parallel" if key == "parallel" else "split_tree", prior)
        self.version = key
        self.direct = key in ("parallel", "direct")

        def weight(i, j, s=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * s / i**0.5)

        self.actor = weight(72, 32)
        self.context = weight(72, 24)
        self.cue = weight(24, 24, 0.34)
        self.norm = weight(24, 24)
        self.hazard = weight(24, 8, 0.3)
        self.intercept = nn.Parameter(torch.zeros(n, 1, 24, device=DEVICE))
        self.ids = tensor(np.arange(10))
        self.blocks = tensor([0, 0, 2, 2] if key == "flat" else [0, 1, 2, 3])

    def forward(self, x, z, e, live, opp):
        parent = super().forward(x, z, e, live, opp)
        n, m = x.shape[:2]
        local = F.dropout(F.silu(x.flatten(1, 2) @ self.context + self.intercept), 0.18, self.training)
        peers = (local * live.reshape(n, m * 10, 1)).view(n, m * 2, 5, 24).sum(2) @ self.cue
        a = F.silu(local @ self.norm + peers.repeat_interleave(5, 1)) @ self.hazard
        u = a.view(n, m, 10, 8)
        single = F.pad((u[..., 4] - 4.7).masked_fill(~live, -1.0e4), (0, 1))
        return parent, u[..., :4] - 2.6, single, u[..., 5] - 4.2

    def loss(self, out, live, opp, y, labels):
        parent, h, single, resid = out
        first = y[..., 0]
        second = y[..., 6]
        loss = super().loss(parent, live, opp, y[..., :6], labels[..., :9])

        def ce(p, t):
            return -p.log_softmax(-1).gather(-1, t[..., None]).squeeze(-1)

        cost = ce(single, second)
        if not self.direct:
            c = first.clamp(max=19)
            col = self.blocks[2 * (c // 10) + c % 2]
            mark = h.gather(-1, col[..., None, None].expand(-1, -1, 10, 1)).squeeze(-1)
            legal = live & (self.ids != c[..., None] // 2)
            conditional = F.pad(mark.masked_fill(~legal, -1.0e4), (0, 1))
            used = labels[..., 9]
            tail = F.binary_cross_entropy_with_logits(resid, labels[..., 8], reduction="none")
            cost = cost + ce(conditional, second) * (first != 20) + (tail * live * (1 - used)).sum(2)
        return loss + 0.75 * cost.mean(1).sum()

    def predict(self, out, live, opp):
        parent, h, single, resid = out
        base = super().predict(parent, live, opp)
        direct = single.softmax(-1)
        onset = base[..., 41:61]
        n, m = onset.shape[:2]
        first = onset.reshape(n, m, 10, 2).sum(3)
        # Shape F,B,first victim,time,second victim.
        choice = h[..., self.blocks].transpose(2, 3).reshape(n, m, 2, 2, 10).repeat_interleave(5, 2)
        allow = live[:, :, None, None, :] & (self.ids[:, None, None] != self.ids)
        raw = F.pad(choice.masked_fill(~allow, -1.0e4), (0, 1)).softmax(-1)
        joint = (raw * onset.reshape(n, m, 10, 2, 1)).sum(3)
        second = joint[..., :10].sum(2)
        total = first + second
        complete = total + (1 - total) * resid.sigmoid() * live
        mass = torch.cat([second, 1 - second.sum(2, keepdim=True)], -1)
        if self.direct:
            mass = direct
            complete = base[..., 21:31]
            joint = torch.zeros_like(joint)
        return torch.cat([base, mass, complete, direct, joint.flatten(2)], -1)


def fit(x, z, e, live, opp, y, aux, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * opp.flatten(1)).flatten(1))
    zm, zs = standard(z, w)
    model = Chain(len(tr), key, rates(w, y[:, 1], y[:, 5], key))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4),
            ((z[k] - zm) * zs).clamp(-4, 4),
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4),
            live[k],
            opp[k],
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), live[k], opp[k], y[k], aux[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = [model.predict(run(k), live[k], opp[k]) for k in idx.split(48, 1)]
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main(extra_only=False):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(KAURI) as f:
        g = dict(f)
    with np.load(FILE) as f:
        a = dict(f)
    with np.load(NYSSA) as f:
        h = dict(f)
    for v in (g, a, h):
        np.testing.assert_array_equal(t["r"], v["r"])
    d = development()[0]
    valid = (t["live"][:, V] & t["live"][:, K]).reshape(-1, 10, 5)
    args = (
        tensor(np.pad(t["roster"], ((0, 0), (0, 56 - t["roster"].shape[1])))),
        tensor(t["live"]),
        tensor(valid),
        tensor(np.c_[t["start"], a["route"], t["won"], t["author"], t["reply"], a["path"], h["second"]]),
        tensor(np.concatenate([t["targets"], (a["lag"] < 999)[..., None], h["used"][..., None]], 2).astype("f")),
    )
    for s in ("strict",) if extra_only else SPLITS:
        split = folds(d, t["r"], s)
        for key in EXTRA if extra_only else MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, e = design(t, g, h, key)
            p = torch.stack([fit(x, args[0], e, *args[1:], split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for lo, hi in ((0, 7), (7, 20), (41, 62), (66, 77), (87, 98)):
                np.testing.assert_allclose(p[:, lo:hi].sum(1), 1, atol=2.0e-6)
            if not key.endswith("parallel"):
                np.testing.assert_allclose(p[:, 1:4].sum(1), p[:, 8:14].sum(1), atol=1.0e-6)
            assert not p[:, 21:31][~t["live"]].any()
            assert not p[:, 77:87][~t["live"]].any()
            if key not in ("parallel", "direct"):
                joint = p[:, 98:].reshape(-1, 10, 11)
                assert not joint[:, np.arange(10), np.arange(10)].any()
                np.testing.assert_allclose(joint.sum(2), p[:, 41:61].reshape(-1, 10, 2).sum(2), atol=1e-6)
                assert (p[:, 77:87] + 1e-6 >= joint.sum(2) + p[:, 66:76]).all()
            np.savez(path(s, key), r=t["r"], pred=p if key == "full" else p[:, :98])
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
