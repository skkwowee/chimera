"""Wavellite. When another opponent interrupts an opening.

At every active development gun kill, for each living T and CT pair,
find the first opposing gun HP involving either in the next five
seconds. A unique mutual injury gets timing, direction and seven
conversion and survival classes as in Variscite. A first tick with
another opponent has priority and is labeled interrupted, early or
late. Simultaneous two-way damage involving nobody else shares the
null with no HP. No events elsewhere can disqualify a matchup.
Multiple disjoint matchups may be correct at one pause.

Primary strict Brier over timely T first, CT first or neither,
mean across living pairs then clocks. Clean requires no new shot
by either and no opposing gun HP for either before +64. Contest
uses shared hazard scores of all matchups involving either endpoint
to normalize the current matchup. Free learns interruption logits
locally. Both use two hazard steps. Direct scores all 45 outcomes
together. Only demo information through the pause enters inputs.
"""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from variscitegate16 import Follow
from variscitenet16 import DEVICE, OUT, REV, SEEDS, SPLITS, K, Sequence, V, fit, load, make, task, tensor

A, B = V[:25], K[:25]
OTHER = np.flatnonzero(((A[:, None] == A) | (B[:, None] == B)) & ~np.eye(25, dtype=bool)) % 25
OTHER = OTHER.reshape(25, 8)
MAIN = ("contest", "free", "direct")
TEST = ("quiet", "delayed", "peer", "teamcue", "still", "static", "wrong", "nogate")


def path(s, key):
    return OUT / f"wavellitenet-{s}-{key}-local.npz"


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(z["i"])
    live = z["live"]
    code = np.full((n, 25), 44)
    when = np.full((n, 25), 321)
    lead = when.copy()
    shots = np.full((n, 10), 321)
    ready = live.copy()
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, x, y, w, k, hp = events[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        gun = (x >= 0) & (w > 0) & (dt > 0)
        duel = gun & (y >= 0) & (x // 5 != y // 5)
        shot = gun & (k == 2) & (dt <= 320)
        np.minimum.at(shots[j], x[shot], dt[shot])
        hit = duel & (k == 0) & (hp > 0) & (dt <= 320)
        ready[j] &= shots[j] >= 64
        ready[j, x[hit & (dt < 64)]] = False
        ready[j, y[hit & (dt < 64)]] = False
        if not hit.any():
            continue
        h = np.full(50, 321)
        np.minimum.at(h, 5 * x[hit] + y[hit] % 5, dt[hit])
        p, q = h[:25], h[REV[:25]]
        own = np.minimum(p, q)
        other = own[OTHER].min(1)
        age = np.minimum(own, other)
        when[j] = age
        lead[j] = np.minimum(age, np.minimum(shots[j, A], shots[j, B]))
        outside = (other <= own) & (other < 321)
        code[j, outside] = 42 + (other[outside] >= 64).astype(int)
        for m in np.flatnonzero((p != q) & (own < other)):
            u = own[m]
            side = int(q[m] < p[m])
            a, b = (B[m], A[m]) if side else (A[m], B[m])
            assert live[j, a] and live[j, b]
            death = (dt >= u) & (dt <= u + 128) & (k == 1)
            lost = death & (y == a)
            conv = death & (y == b) & duel
            ownkill = conv & (x == a)
            trade = ownkill.any() and (lost & duel).any() and dt[ownkill].min() < dt[lost].min()
            end = 6 if trade else 2 * int(conv.any()) + 2 * int(ownkill.any()) + int(lost.any())
            phase = 0 if u < 64 else 1 if lead[j, m] < 64 else 2
            code[j, m] = phase * 14 + side * 7 + end
    valid = live[:, A] & live[:, B] & z["active"][:, None]
    code[~valid] = 44
    phase = np.where(code < 42, code // 14, code - 39)
    assert np.all((phase == 2) == ((phase < 3) & ready[:, A] & ready[:, B]))
    print(
        "timings",
        np.bincount(phase[valid]),
        "clean per clock",
        np.bincount((phase == 2).sum(1)[z["active"]]),
        flush=True,
    )
    return dict(
        phase=phase,
        end=np.where(code < 42, code % 7, 7),
        side=np.where(code < 42, code // 7 % 2, 2),
        code=code,
        ready=ready,
        lag=when,
        lead=lead,
        shots=shots,
        valid=valid,
    )


def labels(z, v, t):
    y, actor, hit = task(z, v, t)
    return y, actor, torch.cat([hit, tensor(t["ready"].astype(int))], 1)


class Opening(Follow):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.outside = nn.Parameter(torch.randn(n, 32, 2, device=DEVICE) * 0.05)
        self.others = tensor(OTHER)

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        silent = (a @ self.fire).view(n, m, 10) + 4 * self.offset
        p = silent.detach().sigmoid()
        chance = (p.index_select(-1, self.dv[:25]) * p.index_select(-1, self.dk[:25])).clamp(0.01, 0.99)
        raw = (h @ self.pairing).view(n, m, 50, 3, 9)
        raw = torch.stack([raw[:, :, :25], raw.index_select(2, self.reverse[:25])], 4)
        shared = raw[..., 0].mean(-1) + 4 * self.bias.squeeze(-1)[:, :, None]
        onset = (shared[..., :2] - 3.5).masked_fill(~op[:, :, :25, None], -1.0e4)
        quiet = shared[..., 2] + torch.logit(chance) * (self.key != "nogate")
        if self.key in ("free", "direct"):
            r = (h @ self.outside).view(n, m, 50, 2)
            rival = 0.5 * (r[:, :, :25] + r.index_select(2, self.reverse[:25])) - 1.8
        else:
            rival = onset[:, :, self.others, :].logsumexp(-2)
        who = raw[..., 1]
        after = raw[..., 2:] + self.last
        status = F.logsigmoid(torch.stack([-quiet, quiet], -1))
        if self.key == "direct":
            time = torch.cat([onset[..., :1], onset[..., 1:] + status], -1)
            flow = time[..., None, None] + who[..., None] + after - 0.9
            law = F.pad(torch.cat([flow.flatten(-3), rival], -1), (0, 1)).log_softmax(-1)
        else:
            now, then = F.pad(torch.stack([onset, rival], -1), (0, 1)).log_softmax(-1).unbind(3)
            then = then + now[..., 2:]
            times = torch.cat([now[..., :1], then[..., :1] + status], -1)
            flow = times[..., None, None] + who.log_softmax(-1)[..., None] + after.log_softmax(-1)
            law = torch.cat([flow.flatten(-3), now[..., 1:2], then[..., 1:]], -1)
        return law, silent

    def loss(self, out, y, actor, hit, live, op):
        dummy = live[..., None].float() * 0
        aux = Sequence.loss(self, (dummy, *out[1:]), y, actor, torch.zeros_like(actor[..., 0]), live, op)
        b = F.binary_cross_entropy_with_logits(out[4], hit[..., 25:].float(), reduction="none")
        lp = out[0].gather(-1, hit[..., :25, None]).squeeze(-1)
        valid = op[:, :, :25]
        value = (lp * valid).sum(-1) / valid.sum(-1).clamp(min=1)
        return aux + (0.55 * (b * live).sum(-1) - 5 * value).mean(1).sum()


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
            assert pred.shape == (len(i), 1126) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :1125].reshape(-1, 25, 45)
            np.testing.assert_allclose(p.sum(-1), 1.0, atol=2.0e-6)
            valid = t["valid"][i]
            assert not p[~valid, :42].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Opening, make_task=labels)
