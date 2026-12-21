"""A continuous clock for the second opposing firearm kill. Development only.

Reuse the shared Larch directed encoder. Conditional on a first killer,
victim and time, assign a rate to each possible second kill between
0 and .5, .5 and 2, and 2 and 5 seconds after it. Stop exposure at the
end of the five-second forecast window. As before, no unique event
includes ties and an earlier end of play. This estimates marginal
incidence in the presence of those endings, not a hazard conditional
on a live round. Approximate a recorded event time by its tick midpoint.

A helper's proximity to each participant in the initial fight is measured
at the original pause. Fit interactions between that spacing and the
identity of the at-risk player. Compare no geometry, rotated geometry,
no time-dependent rates, reversed motion, reassigned cues and no pooling.
Train on the original pause sampler, including first damage and first kill.
No future identities, times or outcomes enter predictive features.

Integrate over four hypothetical first-kill bins and all 50 possible
opening edges. Use one midpoint per bin, plus a two-node quadrature check
on the main fit. Condition only diagnostic probabilities on a realized
first pair and time. Three seeds, independent outer fold parameters.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from gapfresh16 import rotate
from havennet16 import pack
from history16 import OUT, development
from jettynet16 import path as netfile
from jettyscore16 import archive, factors, join
from keelnet16 import SPLITS, I, J, read, scheme
from keelnet16 import path as first
from larchnet16 import Relay, truth
from torch.nn import functional as F
from triggergrid16 import EDGES

MAIN = ("space", "bare")
TEST = ("rotate", "flat", "wrong", "back", "single", "quiet", "clock")
SIZE = 64
STEPS = 200


def path(split, key):
    return OUT / f"marshnet-{split}-{key}-local.npz"


def priors(split, r):
    with np.load(OUT / f"triggerjoint-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        trig = f["time"].astype(float)
    with np.load(netfile(split, "joint")) as f:
        np.testing.assert_array_equal(r, f["r"])
        net = f["p220"].astype(float)
    mass, p, q = factors(trig)
    pair = 0.5 * (net[..., 0] + p)
    smooth = join(mass, pair / pair.sum(2, keepdims=True), 0.5 * (net[..., 1] + q))
    with np.load(archive(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_allclose(
            smooth.sum(1) * (1 - f["law_smooth"][:, 50:]) / smooth.sum((1, 2))[:, None],
            f["law_smooth"][:, :50],
            atol=1.0e-7,
        )
        both = f["law_both200"][:, :50]
    with np.load(first(split, "round")) as f:
        np.testing.assert_array_equal(r, f["r"])
        old = f["q240"][:, 0].astype(float)
    share = smooth.reshape(len(r), 2, 2, 50)
    w = share / share.sum(2, keepdims=True).clip(min=1.0e-40)
    kept = (old[:, :, None] * w).reshape(smooth.shape)
    np.testing.assert_allclose(kept.reshape(len(r), 2, 2, 50).sum(2), old, atol=1.0e-7)
    prior = both[:, None] * smooth / smooth.sum(1, keepdims=True).clip(min=1.0e-40)
    np.testing.assert_allclose(prior.sum(1), both, atol=1.0e-7)
    rate = smooth * old.sum((1, 2))[:, None, None] / smooth.sum((1, 2), keepdims=True)
    return np.stack([kept, smooth, prior, rate, trig], 1).astype("f")


def geometry(z, key):
    d, h = development()[:2]
    x = h[z["r"], -1, :, :3].astype("f")
    live = h[z["r"], -1, :, 5] > 0
    np.testing.assert_array_equal(live, z["valid"].reshape(-1, 10, 5).any(2))
    if key == "rotate":
        x = x[np.arange(len(x))[:, None], rotate(live)]
    dist = np.linalg.norm(x[:, None] - x[:, :, None], axis=-1)
    return tensor(np.exp(-dist / 700).reshape(-1, 100).astype("f"))


class Hazard(Relay):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.register_buffer("lower", tensor([0.0, 0.5, 2.0]))
        self.register_buffer("width", tensor([0.5, 1.5, 3.0]))
        # Distances from the second shooter to the opener and victim.
        self.register_buffer("a", tensor(10 * I[:, None] + I))
        self.register_buffer("b", tensor(10 * J[:, None] + I))
        self.register_buffer("scale", tensor([1.0, 0.45, 0.0]))

    def span(self, until):
        return torch.minimum((until[..., None] - self.lower).clamp_min(0), self.width)

    def score(self, q, k, i, t, live, dist):
        # Edge scores are shared across opening pairs and candidate replies.
        take = 1.0 - t[..., None] / 5.0
        a = q[..., 4:10] + (take - 0.5) * q[..., 10:16]
        count = torch.bmm(q[..., 16:24], k[..., 24:32].transpose(1, 2)) * 0.35
        grade = self.grade[i]
        same = grade[..., 1]
        dies = grade[..., 2]
        value = (grade * (a[..., :3] + self.plus)[:, :, None]).sum(-1) + count
        if self.key != "bare":
            row = torch.arange(len(q), device=DEVICE)[:, None, None]
            da = dist[row, self.a[i]]
            db = dist[row, self.b[i]]
            # Relative support can differ for the trade vs a parallel fight.
            f = q[..., 38:42]
            value = (
                value
                + da * (f[..., 0, None] + f[..., 2, None] * dies)
                + db * (f[..., 1, None] + f[..., 3, None] * same)
            )
        # The shape across reply delays can depend on focus and opener.
        early = q[..., 42, None] * same + q[..., 43, None] * dies
        raw = value[..., None] + a[..., None, 3:6] + k[:, None, :, 32:35] + early[..., None] * self.scale
        if self.key == "flat":
            raw = raw.mean(-1, keepdim=True).expand_as(raw)
        valid = self.legal[i] & live[:, None, :]
        lograte = (raw - 5.9).clamp(-18, 2)
        rates = lograte.exp() * valid[..., None]
        down = q[..., 35:38] + (take - 0.5) * q[..., 44:47] + self.prior_down
        # No exposure when the opener falls at the last possible tick.
        budget = (5.0 - t).clamp(0.0, 5.0) / 3.0
        return rates, lograte, down, budget

    def future(self, q, k, i, t, live, dist):
        rates, _, down, budget = self.score(q, k, i, t, live, dist)
        intensity = rates.sum(2)
        volume = self.span(5.0 - t) * intensity
        cumulative = volume.cumsum(2)
        before = F.pad(cumulative[:, :, :2], (1, 0))
        chance = (-before).exp() * (-torch.expm1(-volume))
        edge = rates * (chance / intensity.clamp_min(1.0e-20))[:, :, None]
        stop = (-cumulative[:, :, 2]).exp()
        more = edge.sum(3)
        own, _, dies = self.grade[i].unbind(-1)
        again = (more * own).sum(2)
        reverse = (more * (1.0 - own - dies)).sum(2)
        prompt = edge[:, :, :, :2].sum(3) * dies
        early = prompt.sum(2)
        late = (edge[..., 2] * dies).sum(2)
        after = torch.stack([stop, again, reverse], -1)
        dead = after * (-torch.expm1(-budget[..., None] * down.clamp(-15, 1).exp()))
        safe = after - dead
        cond = torch.stack(
            [safe[:, :, 0], dead[:, :, 0], safe[:, :, 1], dead[:, :, 1], early, safe[:, :, 2], dead[:, :, 2] + late], 2
        )
        return cond, more, prompt


def labels(z):
    a, _, _, ok, residual, which, fallen = truth(z)
    lag, _, second = z["delay"].T
    who = z["pos"][:, 2]
    time = np.minimum(lag, 320) / 64.0
    elapsed = np.where(who < 50, (second - lag - 0.5) / 64.0, 5.0 - time)
    assert (elapsed >= 0).all()
    y = np.eye(51, dtype="f")[who, :50, None] * np.eye(3, dtype="f")[np.searchsorted([0.5, 2.0], elapsed), None, :]
    return a, tensor(time.astype("f")), tensor(elapsed.astype("f")), tensor(y), ok, residual, which, fallen


def one(data, key, seed):
    (tr, te, x, active, mu, scale, y, _), labels, importance, dist = data
    ix, t, elapsed, event, firstok, residual, which, fallen = labels
    torch.manual_seed(seed)
    n = len(tr)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    row = tensor(np.arange(n))[:, None]
    local = tensor(np.arange(SIZE))[None, :]
    net = Hazard(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.08, fused=True)

    def encode(idx):
        return net(((x[idx] - mu) * scale).clamp(-5, 5), active[idx])

    for idx in draws.unbind(1):
        opt.zero_grad(set_to_none=True)
        k = encode(idx)
        opening = (k[..., :4] + net.bias2).masked_fill(~active[idx][..., None], -1e4)
        op = F.pad(opening.transpose(2, 3).reshape(n, SIZE, 2, 2, 50), (0, 1))
        main = -(F.log_softmax(op, -1) * y[idx]).sum((-1, -2))
        q = k[row, local, ix[idx]].reshape(-1, 1, 48)
        flat = idx.flatten()
        rates, lograte, d, budget = net.score(
            q, k.reshape(-1, 50, 48), ix[flat, None], t[flat, None], active[flat], dist[flat]
        )
        reply = (rates[:, 0].sum(1) * net.span(elapsed[flat])).sum(1) - (lograte[:, 0] * event[flat]).sum((1, 2))
        down = d.view(n, SIZE, 3).gather(2, which[idx].unsqueeze(-1)).squeeze(-1)
        cumulative = budget.view(n, SIZE) * down.clamp(-15, 1).exp()
        mortality = torch.where(fallen[idx] > 0, -torch.log((-torch.expm1(-cumulative)).clamp_min(1.0e-12)), cumulative)
        loss = (
            reply.view(n, SIZE) * firstok[idx] + mortality * residual[idx] + 0.7 * main[:, :, 0] + 0.35 * main[:, :, 1]
        )
        loss = (loss * importance[row, idx]).mean(1).sum()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
        loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
        back = tensor(np.argsort(np.where(te)[1]))
        hidden = torch.cat([encode(idx) for idx in held.split(96, 1)], 1)[loc][back]
        assert hidden.isfinite().all()
    return net, hidden


@torch.no_grad()
def forecast(net, x, live, dist, p, a, lag, quad):
    n = len(x)
    i = tensor(np.arange(200) % 50)[None].expand(n, -1)
    times = np.array([1, *EDGES])
    mid = (times[1:] + times[:-1] - 1) / 2
    half = (times[1:] - times[:-1]) / 2
    bundle = []
    idx = torch.arange(n, device=DEVICE)[:, None]
    diag = net.future(x[idx, a[:, None]], x, a[:, None], lag[:, None], live, dist)
    bundle.extend([diag[0][:, 0], diag[1][:, 0]])
    for u in [0, -1 / np.sqrt(3), 1 / np.sqrt(3)] if quad else [0]:
        clock = tensor(np.repeat((mid + u * half) / 64.0, 50).astype("f"))[None].expand(n, -1)
        cond, more, prompt = net.future(x.repeat(1, 4, 1), x, i, clock, live, dist)
        joint = (p[..., None] * cond.reshape(n, 1, 4, 50, 7)).reshape(n, p.shape[1], 2, 2, 2, 25, 7).sum((3, 5))
        mass = p.view(n, p.shape[1], 200)
        nextpair = torch.bmm(mass, more)
        trade = torch.bmm(mass, prompt)
        bundle.extend([joint.reshape(n, p.shape[1], 4, 7), nextpair, trade])
    if quad:
        return bundle[:5] + [(bundle[k] + bundle[k + 3]) * 0.5 for k in [5, 6, 7]]
    return bundle


def train(z, split, key, prior):
    start = time.monotonic()
    pack0 = pack(z, key, split)
    train, test = pack0[:2]
    use = test.any(0)
    label = labels(z)
    dist = geometry(z, key)
    weight = tensor(scheme(z["group"], train, test, key))
    data = (pack0, label, weight, dist)
    r = z["r"][use]
    ok = tensor(use)
    live = pack0[3][ok]
    masked = dist[ok]
    p = tensor(prior if key == "space" else np.ascontiguousarray(prior[:, :1]))
    full = key == "space"
    a = label[0][ok]
    t = label[1][ok]
    out = []
    for seed in SEEDS:
        net, x = one(data, key, seed)
        result = []
        for s in range(0, len(x), 384):
            ids = slice(s, s + 384)
            result.append(forecast(net, x[ids], live[ids], masked[ids], p[ids], a[ids], t[ids], full))
        out.append([torch.cat(v) for v in zip(*result, strict=True)])
    names = ["given", "second", "joint", "pair", "trade"] + (["integrated", "edges", "returns"] if full else [])
    bank = {
        key0: torch.stack(vals).mean(0).cpu().numpy() for key0, vals in zip(names, zip(*out, strict=True), strict=True)
    }
    np.testing.assert_allclose(bank["given"].sum(1), 1.0, atol=1.0e-6)
    for kind, pairs, trades in [("joint", "pair", "trade")] + ([("integrated", "edges", "returns")] if full else []):
        j = bank[kind]
        np.testing.assert_allclose(j.sum((2, 3)), p.sum((2, 3)).cpu().numpy(), atol=1.0e-6)
        np.testing.assert_allclose(j[..., 4].sum(2), bank[trades].sum(2), atol=1.0e-6)
        np.testing.assert_allclose(j[:, :, :, 2:].sum((2, 3)), bank[pairs].sum(2), atol=1.0e-6)
        assert not (bank[pairs] * ~z["valid"][use, None]).any()
    np.savez(path(split, key), r=r, **bank)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = read()
    for split in [args.split] if args.split else SPLITS:
        r = z["r"][z[split + "_test"].any(0)]
        prior = priors(split, r)
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            train(z, split, key, prior)
