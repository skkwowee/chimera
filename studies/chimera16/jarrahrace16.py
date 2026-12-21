"""Jarrah · what happens to the killer in the next five seconds?

Each regular preplant pause forecasts a death within three seconds via
frozen Iroko held probabilities. For each possible killer, next examine
the five seconds strictly after that death within the round. Among the
original victim's remaining teammates, does one gun-kill the killer
first (Stop), does the killer get another gun kill first (Repeat), or
neither? This counts only gun kills linking the killer and that team.
Retain helpers who may die earlier in the sequence. Other interactions
may intervene. Earliest opposing gun HP or lethal gun event involving
the killer and an eligible helper defines first contact, in either
direction. Tied events use tape order. No future positions as inputs.

Fixed secondary hypothesis before running the extended horizon.
Forecast the three continuations by integrating over the first contact
partner and direction, vs a direct model with identical first contact
supervision. Primary for this horizon is strict all-pause seven-class
Brier (no initial death plus three continuations per victim side).
Conditional scores on actual initial kills are diagnostic only. Contact
can have a different partner from the subsequent kill. Track predicted
contact identities on both sides but never describe them as known to a
player. No actual contact is used for a held prediction.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS
from estuarynet16 import tensor
from history16 import OUT, development
from irokobank16 import BANK
from jarrahbank16 import cache
from jarrahnet16 import Answer, design, fit
from torch.nn import functional as F

MAIN = ("chain", "direct")
CONTROL = ("tie", "other", "still", "mute", "side", "flip", "no_eye", "earlier", "team")


def path(s, key):
    return OUT / f"jarrahrace-{s}-{key}-local.npz"


def race(t):
    b = np.flatnonzero(t["author"] >= 0)
    v = t["start"][b] // 2
    k = 5 * (1 - v // 5) + t["author"][b]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(ev[:, 0], [t["g"][b], t["g"][b] + 1])
    z = np.full((len(b), 6), 999)
    z[:, 0] = 10
    z[:, 1] = 0
    for p, r in enumerate(b):
        _, tick, i, j, gun, kind, hp = ev[lo[p] : hi[p]].T
        lag = tick - t["clock"][r]
        start = t["delay"][r]
        partner = np.where(i == k[p], j, i)
        link = ((i == k[p]) | (j == k[p])) & (partner >= 0) & (partner // 5 == v[p] // 5) & (partner != v[p])
        good = link & (gun == 1) & (lag > start) & (lag <= start + 320)
        first = np.flatnonzero(good & (((kind == 0) & (hp > 0)) | (kind == 1)))
        kill = np.flatnonzero(good & (kind == 1))
        if len(first):
            a = first[0]
            assert t["live"][r, partner[a]]
            z[p, 0] = 2 * (partner[a] % 5) + (i[a] == k[p])
            z[p, 2] = lag[a]
        if len(kill):
            a = kill[0]
            z[p, 1] = 1 + int(i[a] == k[p])
            z[p, 3:] = lag[a], i[a], j[a]
            assert z[p, 2] <= lag[a]
    assert (z[:, 2] >= t["delay"][b]).all()
    full = np.full((len(t["r"]), 6), 999)
    full[:, 0] = 10
    full[:, 1] = 0
    full[b] = z
    return full


class Continuation(Answer):
    def __init__(self, n, key):
        super().__init__(n, key)
        self.base = tensor([-2.7, -2.7, 0.7, -0.75, -0.75, 0.7])

    def split(self, p, ok):
        first = p[..., :2].masked_fill(~ok[..., None], -1e4).flatten(-2)
        logits = F.pad(first, (0, 1))
        out = p[..., 2:].unflatten(-1, (2, 2))
        if self.key == "direct":
            end = out.mean(-2).masked_fill(~ok[..., None], -1e4).logsumexp(-2) - 2.7
        else:
            if self.key == "tie":
                out = out.mean(-2, keepdim=True).expand_as(out)
            end = out.flatten(-3, -2)
        return logits, F.pad(end, (1, 0))

    def loss(self, p, ok, q, y):
        when, partner, outcome = q.unbind(2)
        observed = p.gather(2, when[..., None, None, None].expand(-1, -1, 1, 5, 6)).squeeze(2)
        logits, end = self.split(observed, ok)
        contact = -logits.log_softmax(-1).gather(-1, partner[..., None]).squeeze(-1)
        if self.key != "direct":
            end = end.gather(2, partner.clamp(max=9)[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
        loss = -end.log_softmax(-1).gather(-1, outcome[..., None]).squeeze(-1)
        if self.key != "direct":
            loss = loss * (partner < 10)
        return (loss + contact).mean(1).sum()

    def predict(self, x, ok):
        p = self(x, ok)
        logits, end = self.split(p, ok[:, :, None])
        weight = logits.softmax(-1)[..., :10]
        contact = weight.unflatten(-1, (5, 2))
        prob = end.softmax(-1)[..., 1:]
        if self.key != "direct":
            prob = (weight[..., None] * prob).sum(-2)
        # Same storage interface as Answer. Continuations are team
        # probabilities. Divide equally over eligible slots, sum on load.
        share = ok.float() / ok.sum(-1, keepdim=True).clamp(min=1)
        total = prob[..., None, :] * share[:, :, None, :, None]
        return torch.cat([total, contact, torch.zeros_like(contact)], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    data, obs, lookup = cache(t)
    event, y, _, ix = obs
    outcome = race(t)
    print(np.bincount(outcome[ix, 1]), np.bincount(outcome[ix, 0]), flush=True)
    obs = event, y, tensor(np.c_[t["start"][ix] % 2, outcome[ix, :2]]), ix
    for s in SPLITS:
        plan = design(d, t, s, obs, lookup)
        for key in MAIN + (CONTROL if s == "strict" else ()):
            ts = time.monotonic()
            result, actual = fit(t, data, obs, plan, key, Continuation)
            mass = result[:, :, :2].reshape(-1, 2, 5, 2).sum(2)
            assert (mass.sum((1, 2)) <= 1.000001).all()
            np.savez(path(s, key), r=t["r"], mass=mass, contact=result[:, :, 2:4], ix=ix, cond=actual[:, :, :2].sum(1))
            print(s, key, round(time.monotonic() - ts, 2), flush=True)


if __name__ == "__main__":
    main()
