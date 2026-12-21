"""Juniper. Learn who wins a contest separately from when the pair meets.

At each regular development clock score 25 unordered cross-team pairs.
Within each timing bin learn two directional scores for contact, pool
by logsumexp, then split that mass with different logits for the T or
CT getting the kill. Repeat for first gun HP damage. Compare an ordinary
50-way directed race with the same width. Times split at tick 64.
Suppress the second bin if the first has fired. Ties are outside.

From a prospective first kill, score reply and survival as in Keel.
From a prospective first injury, score which side gets the first kill
and whether the same pair, a teammate hitting the same target or
another pair is responsible. Include no kill. With no unique injury,
predict a separate three-way distribution from both teams. Windows are
three seconds for injuries and five for kills. This is a joint outcome
model, never assuming an injury necessarily precedes the kill. Integrate
all these paths at test time. Only training losses select actual events.

Joint includes all losses. Plain uses directed races with all losses.
Solo only uses kill loss with split direction. Light drops the injury
to kill loss, simple keeps both races with no continuation, strong
adds extra orientation supervision. Swap, stale, quiet affect the added
cue responses. Peer replaces personal weapon features with a living
ally's. Reverse reverses projection and single drops communication.
All cues are spectator estimates. No fitted held forecasts as input.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from birchnet16 import extra, lanes
from estuarynet16 import SEEDS, tensor
from havennet16 import pack
from history16 import OUT
from keelnet16 import SPLITS, I, J, scheme
from larchnet16 import Relay
from shoalgrid16 import REV
from tarnnet16 import inputs
from torch.nn import functional as F

MAIN = ("joint", "plain", "solo")
TEST = ("light", "simple", "strong", "quiet", "swap", "stale", "peer", "reverse", "single")
STEPS = 208
SIZE = 64


def path(s, k):
    return OUT / f"junipernet-{s}-{k}-local.npz"


def design(z, b, key):
    gun = z["peer" if key == "peer" else "weapon"]
    f = gun.shape[2] // 2
    arm = gun[:, :, :8]
    blade = arm * z["base"][:, :, :1]
    face = gun[:, :, f + 8 : f + 9]
    cues = b[{"swap": "swap", "stale": "prior"}.get(key, "react")] * (key != "quiet")
    path = lanes(z, b, "reverse" if key == "reverse" else "sync")
    update = np.concatenate([path, cues, blade, arm * face], 2)
    return dict(z, weapon=gun, base=np.concatenate([z["base"], update], 2))


def following(z):
    # Index 0 none. Odd indices favor the hurt source's side.
    kill, h = z["pos"][:, :2].T
    a, b = np.minimum(kill, 49), np.minimum(h, 49)
    y = np.select(
        [kill == 50, kill == h, a == REV[b], J[a] == J[b], J[a] == I[b], I[a] // 5 == I[b] // 5],
        [0, 1, 2, 3, 4, 5],
        default=6,
    )
    role = np.where(kill == 50, 0, 1 + a // 25)
    ok = (h < 50) & (kill < 50)
    np.testing.assert_array_equal((y[ok] % 2 == 1), (role[ok] == 1 + h[ok] // 25))
    return y, role


def labels(z):
    y, role = following(z)
    a, h = z["pos"][:, :2].T

    def index(v, k):
        return np.minimum(v, 49) + 50 * (z["delay"][:, k] >= 64)

    return tuple(map(tensor, [index(a, 0), index(h, 1), z["outcome"], y, role, a < 50, h < 50]))


class Duel(Relay):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.rev = tensor(REV)
        self.replies = tensor([0.0, -3.5, -1.3, -3.0, -1.6, -2.0, -2.5, 0.0, -4.0, -2.0, -4.0, -2.0, -2.6, -3.5])
        self.conversion = tensor([-0.9, 0.0, -2.0, -2.0, -2.3, -1.8, -1.8] * 2)
        self.no_hit = tensor([0.0, -3.0, -3.0])
        self.needs = tensor([False, False, True, True, True, True, True])
        self.actors = tensor(I)

    def forward(self, x, active):
        n, m = active.shape[:2]
        raw = super().forward(x, active)
        rate = raw[..., :4] + self.bias2
        reverse = raw[:, :, self.rev, :8]
        gap = raw[..., 4:8] - reverse[..., 4:8]
        if self.key != "plain":
            rate = torch.logaddexp(rate, reverse[..., :4] + self.bias2) + F.logsigmoid(gap)
        logits = F.pad(rate.masked_fill(~active[..., None], -1e4).transpose(2, 3), (0, 1))
        risk = logits.reshape(n, m, 2, 2, 51)
        count = active.reshape(n, m, 10, 5).sum(-1)
        last = count[:, :, self.actors] == 1
        reply = (raw[..., 8:22] + self.replies).reshape(n, m, 50, 2, 7)
        reply = reply.masked_fill(last[..., None, None] & self.needs, -1e4).transpose(2, 3)
        convert = (raw[..., 22:36] + self.conversion).reshape(n, m, 50, 2, 7).transpose(2, 3)
        side = (raw[..., 36:38] * active[..., None]).reshape(n, m, 2, 25, 2)
        score = side[..., 0].sum(3) * 0.08 + side[..., 1].amax(3)
        absent = F.pad(score, (1, 0)) + self.no_hit
        return risk, reply, convert, absent, gap


def one(batch, labels, weight, key, seed):
    tr, te, x, live, mu, scale, y, _ = batch
    a, h, reply, convert, side, kill, hurt = labels
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(u), (STEPS, SIZE)) for u in tr]))
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Duel(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.08, fused=True)

    def predict(i):
        return net(((x[i] - mu) * scale).clamp(-5, 5), live[i])

    for i in draws.unbind(1):
        opt.zero_grad(set_to_none=True)
        race, q, c, absent, gap = predict(i)
        ce = -(F.log_softmax(race, -1) * y[i]).sum((3, 4))
        value = ce[:, :, 0]

        def loss(v, t, i=i):
            return -F.log_softmax(v, -1).gather(2, t[i][..., None]).squeeze(2)

        if key != "solo":
            value = value + 0.55 * ce[:, :, 1]
        if key not in ("solo", "simple"):
            value = value + 0.65 * kill[i] * loss(q.flatten(2, 3)[row, col, a[i]], reply)
            if key != "light":
                branch = loss(c.flatten(2, 3)[row, col, h[i]], convert)
                value = value + 0.4 * torch.where(hurt[i], branch, loss(absent, side))
        if key == "strong":
            direction = (F.softplus(-gap.transpose(2, 3)) * y[i].reshape(n, SIZE, 4, 51)[..., :50]).sum((2, 3))
            value = value + direction
        objective = (value * weight[row, i]).mean(1).sum()
        objective.backward()
        opt.step()
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    ok = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    net.eval()
    with torch.no_grad():
        out = []
        for i in held.split(96, 1):
            r, q, c, p, _ = predict(i)
            r = r.softmax(-1)
            first = r[:, :, :, 0, :50]
            later = r[:, :, :, 1, :50] * r[:, :, :, 0, 50:]
            out.append((torch.stack([first, later], 3), q.softmax(-1), c.softmax(-1), p.softmax(-1)))
        return [torch.cat(u, 1)[ok][back].cpu().numpy() for u in zip(*out, strict=True)]


def run(z, b, s, key):
    start = time.monotonic()
    batch = pack(design(z, b, key), "linked", s)
    tr, te = batch[:2]
    use = te.any(0)
    target = labels(z)
    weight = tensor(scheme(z["group"], tr, te, "root"))
    fits = [one(batch, target, weight, key, seed) for seed in SEEDS]
    race, q, c, p = [np.mean(col, 0) for col in zip(*fits, strict=True)]
    assert np.isfinite(race).all() and race.min() >= 0 and race.sum((2, 3)).max() < 1.00001
    assert not (race * ~z["valid"][use, None, None]).any()
    out = dict(kill=race[:, 0])
    if key != "solo":
        out.update(hurt=race[:, 1])
    if key not in ("solo", "simple"):
        out.update(cond=q)
        if key != "light":
            out.update(after=c, absent=p)
        for v in (q, c, p):
            np.testing.assert_allclose(v.sum(-1), 1, atol=1e-6)
    np.savez(path(s, key), r=z["r"][use], **out)
    print(
        s, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, b = extra(*inputs())
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            run(z, b, s, key)
