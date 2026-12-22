"""Variscite. Predict the next injury early enough to review an opening.

All active development gun kills. First opposing gun HP within +320
ticks. Multiple directed pairs tied on that tick share the null with
no hit. Split early HP (<64), later HP with an earlier new discharge
by either actor (<64) and clean HP (neither occurs before +64). No
exclusion for previous activity, events elsewhere or early endings.
From that first hit allow two more seconds for the attacker's side
to kill the target by gun, and for the attacker to die by any cause.
Endings 0/1 no conversion alive/dead, 2/3 ally converts alive/dead,
4/5 shooter converts alive/dead, 6 shooter converts then dies to an
opposing gun strictly later inside the same deadline. Round end
freezes outcomes. All future events are labels only.

Primary strict summed Brier on 50 clean directed pairs plus null,
Meeting versus Direct. Meeting predicts whether the early race ends,
then late or clean. Predict an unordered matchup, then hit direction
and outcome. Race scores directed pairs directly. Direct has one
softmax over all 1051 outcomes. Strict controls use Meeting unless
specified. Joint drops the early gate. Spectator inputs only.
"""

import time

import numpy as np
import torch
from dahliabank16 import REV, K, V
from rubynet16 import DEVICE, OUT, SEEDS, SPLITS, Race, Sequence, fit, load, task, tensor
from topaznet16 import inputs as make
from torch import nn
from torch.nn import functional as F

MAIN = ("meeting", "direct", "race")
TEST = ("joint", "quiet", "delayed", "peer", "teamcue", "still", "static", "wrong")


def path(s, key):
    return OUT / f"variscitenet-{s}-{key}-local.npz"


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["i"])
    lag = np.full(n, 321)
    lead = lag.copy()
    phase = np.full(n, 3)
    edge = np.full(n, 50)
    end = np.full(n, 7)
    fallen = np.full((n, 2), 449)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, a, b, w, k, hp = ev[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        gun = (w > 0) & (a >= 0)
        duel = gun & (b >= 0) & (a // 5 != b // 5)
        hit = duel & (k == 0) & (hp > 0) & (dt > 0) & (dt <= 320)
        if not hit.any():
            continue
        u = dt[hit].min()
        at = hit & (dt == u)
        pairs = np.unique(5 * a[at] + b[at] % 5)
        if len(pairs) != 1:
            continue
        e = pairs.item()
        x, y = V[e], K[e]
        assert z["live"][j, x] and z["live"][j, y]
        shot = gun & (k == 2) & ((a == x) | (a == y)) & (dt > 0) & (dt < u)
        warning = dt[shot].min(initial=u)
        lag[j] = u
        lead[j] = warning
        phase[j] = 0 if u < 64 else 1 if warning < 64 else 2
        edge[j] = e
        died = (k == 1) & (dt >= u) & (dt <= u + 128)
        gone = died & (b == x)
        lost = died & (b == y)
        fallen[j] = [dt[gone].min(initial=449), dt[lost].min(initial=449)]
        converted = lost & duel
        solo = converted & (a == x)
        traded = solo.any() and (gone & duel).any() and fallen[j, 1] < fallen[j, 0]
        end[j] = 6 if traded else 2 * int(converted.any()) + 2 * int(solo.any()) + int(gone.any())
    named = edge < 50
    code = np.where(named, ((phase * 50 + edge) * 7 + end), 1050)
    print("clock, fate", np.bincount(phase[z["active"]]), np.bincount(end[named]), flush=True)
    return dict(phase=phase, lag=lag, lead=lead, edge=edge, end=end, fallen=fallen, code=code[:, None])


class Encounter(Race):
    def __init__(self, n, da, de, dz, key):
        Sequence.__init__(self, n, da, de, dz, key)
        self.pairing = nn.Parameter(torch.randn(n, 32, 27, device=DEVICE) * 0.055)
        self.bias = nn.Parameter(torch.zeros(n, 1, 3, 1, device=DEVICE))
        self.cost = tensor(np.array([-4.1, -5.5, -4.5], "f").reshape(3, 1))
        self.last = tensor(np.array([-0.95, -1.25, -2.0, -3.0, -1.3, -4.0, -2.6], "f"))
        self.reverse = tensor(REV)

    def onset(self, start):
        if self.key == "joint":
            return F.pad(start.flatten(-2), (0, 1)).log_softmax(-1)
        early = F.pad(start[:, :, 0], (0, 1)).log_softmax(-1)
        later = F.pad(start[:, :, 1:].flatten(-2), (0, 1)).log_softmax(-1)
        return torch.cat([early[..., :-1], early[..., -1:] + later], -1)

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        raw = (h @ self.pairing).view(n, m, 50, 3, 9).transpose(2, 3)
        start = (raw[..., 0] + self.cost + 4 * self.bias).masked_fill(~op[:, :, None], -1.0e4)
        finish = raw[..., 2:] + self.last
        if self.key == "direct":
            return F.pad((start[..., None] + finish).flatten(-3), (0, 1)).log_softmax(-1).unsqueeze(2)
        if self.key == "race":
            q = self.onset(start)
            logpair = q[..., :150].view(n, m, 3, 50)
        else:
            symmetric = (start + start.index_select(-1, self.reverse)) * 0.5
            q = self.onset(symmetric[..., :25] + 0.69)
            one = q[..., :75].reshape(n, m, 3, 25)
            both = torch.cat([one, one.index_select(-1, self.reverse[25:])], -1)
            direction = raw[..., 1]
            logpair = both + F.logsigmoid(direction - direction.index_select(-1, self.reverse))
        branch = logpair[..., None] + finish.log_softmax(-1)
        return torch.cat([branch.flatten(-3), q[..., -1:]], -1).unsqueeze(2)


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
            assert pred.shape == (len(i), 1052) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :1051]
            np.testing.assert_allclose(p.sum(1), 1.0, atol=2.0e-6)
            edges = p[:, :1050].reshape(-1, 3, 50, 7).sum((1, 3))
            assert not edges[~(z["live"][i][:, V] & z["live"][i][:, K])].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Encounter)
