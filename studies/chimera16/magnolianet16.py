"""Magnolia. After a kill predict each opponent's role in a return.

All active development clocks, two seconds. For each living focal
player, name their gun killer and which second, or none. Also name
the gun killer if they live to +128. For every opponent predict five
joint events requiring a gun death of the focal player. The opponent
survives through two seconds, hit the focal player, took firearm
damage from them, fired, or died at their hands before the return.
The latter four include through the lethal tick except for the prior
kill. No opposing gun death maps all five to zero. Use only uniquely
assigned shooters. Current poses, actions, estimates of smoke, sight,
flash and cues cover both sides and are for offline spectators.

Direct predicts a second categorical law for a surviving shooter
and separate binary events per opponent. Bound factors through the
predicted lethal source and time. The named shooter can only survive
on paths where that shooter kills. Condition other outputs on whether
the opponent is credited. Detached stops gradients through the lethal
distribution on those tasks. The distribution itself is always learned.
Strict primary named safe trade across the ten times and names plus
null for the original killer. Compare Bound with Direct. Secondary
opponent survival scores average live opponents within each clock.
"""

import time

import numpy as np
import torch
from dahliabank16 import REV, K, V
from gentiannet16 import DEVICE, OUT, SEEDS, SPLITS, Exchange, fit, load, tensor
from irisnet16 import make
from jasminenet16 import shooter
from torch import nn
from torch.nn import functional as F

MAIN = ("bound", "direct", "detached")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "swap", "lane", "wrong", "back", "local")


def path(s, key):
    return OUT / f"magnolianet-{s}-{key}-local.npz"


def targets(z):
    tag = shooter(z)
    live = z["live"]
    lost = z["lost"]
    n = len(live)
    valid = live[:, V] & live[:, K]
    source = tag[:, V]
    named = (source < 10) & valid
    picked = named & (source % 5 == K % 5)
    safe = picked & (lost[:, K] > 128)
    short = np.where(safe.reshape(n, 10, 5).any(2), tag, 10)
    response = np.zeros((n, 50, 5), bool)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for k, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, w, kind, hp = ev[l:h].T
        dt = tick - z["tick"][k]
        legal = (dt > 0) & (dt <= 128) & (i >= 0) & (w > 0)
        edge = i * 5 + j % 5
        enemy = legal & (j >= 0) & (i // 5 != j // 5)
        damage = enemy & (kind == 0) & (hp > 0)
        given = damage & (dt <= lost[k, j.clip(0, 9)])
        taken = damage & (dt <= lost[k, i.clip(0, 9)])
        dead = enemy & (kind == 1) & (dt < lost[k, i.clip(0, 9)])
        response[k, REV[edge[given]], 1] = True
        response[k, edge[taken], 2] = True
        response[k, edge[dead], 4] = True
        first = np.full(10, 129)
        fired = legal & (kind == 2)
        np.minimum.at(first, i[fired], dt[fired])
        response[k, :, 3] = first[K] <= lost[k, V]
    response[:, :, 0] = lost[:, K] > 128
    response &= named[..., None]
    use = z["active"][:, None] & valid
    assert not (use & picked & response[:, :, 4]).any()
    assert not (use & response[:, :, 0] & response[:, :, 4]).any()
    assert not (use & ~named & response.any(2)).any()
    print(
        "targets",
        response[use].sum(0),
        "credited",
        response[use & picked].sum(0),
        int((use & picked).sum()),
        flush=True,
    )
    return tag, short, response.reshape(n, 10, 5, 5).astype(int)


def task(z, v):
    tag, short, events = targets(z)
    extra = np.stack([tag, short, v["choice"], v["first"], v["fate"]], 2)
    return tensor(z["frame"].win.to_numpy(int, copy=True)), tensor(extra), tensor(events)


def logp(p):
    return p.clamp_min(1.0e-9).log()


class Reply(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.follow = nn.Parameter(torch.randn(n, 32, 12, device=DEVICE) * 0.065)
        self.bias = nn.Parameter(torch.zeros(n, 1, 1, 1, 12, device=DEVICE))
        self.prior_reply = tensor(np.array([0.0, 0.0, 1.9, 2.7, 1.8, -3.0, -2.6, 0.0, -2.7, 3.0, -1.0, 4.0], "f"))
        self.prior_end = tensor(np.array([0.0, -2.6, -2.7, -5.0, -5.0], "f"))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        active = op.view(n, m, 10, 5)
        r = (h @ self.follow).view(n, m, 10, 5, 12) + 5 * self.bias

        def source(logits):
            return F.pad(
                logits.masked_fill(~active[..., None], -1.0e4).transpose(-2, -1).flatten(-2), (0, 1)
            ).log_softmax(-1)

        law = source(r[..., :2] - 4.05)
        if self.key == "direct":
            safe = source(r[..., 2:4] - 4.25)
            v = (r[..., 4:9] - 3.5).sigmoid()
        else:
            q = law[..., :10].exp().unflatten(-1, (2, 5)).transpose(-1, -2)
            if self.key == "detached":
                q = q.detach()
            own = q.sum(-1)
            other = (own.sum(-1, keepdim=True) - own).clamp_min(0)
            r = r + self.prior_reply
            secure = q * r[..., 2:4].sigmoid()
            survive = secure.sum(-1)
            safe = logp(torch.cat([secure.transpose(-2, -1).flatten(-2), 1 - survive.sum(-1, keepdim=True)], -1))
            # Separate reported weapon fire and HP loss. Missing records are possible.
            more = r[..., 4:9].sigmoid() * other[..., None]
            flare = own * r[..., 9].sigmoid()
            v = more + torch.stack(
                [survive, own * r[..., 11].sigmoid(), own * r[..., 10].sigmoid(), flare, 0 * own], -1
            )
        dmg = (h @ self.events).view(n, m, 50, 8).masked_fill(~op[..., None], -1.0e4)
        touch = F.pad(dmg.view(n, m, 10, 5, 8).transpose(-2, -1).flatten(-2) - 4.8, (0, 1))
        return law, safe, v * active[..., None], touch, core[1], core[2]

    def loss(self, out, y, actor, hit, live, op):
        law, safe, v, touch, unit, value = out
        tag, short, code, fire, fate = actor.unbind(-1)

        def ce(p, c):
            return -p.gather(-1, c[..., None]).squeeze(-1)

        aux = (
            0.52 * ce(touch.log_softmax(-1), code)
            + 0.24 * ce(unit[..., 5:8].log_softmax(-1), fire)
            + 0.3 * ce((unit[..., :5] + self.prior_end).log_softmax(-1), fate)
        )
        act = ce(law, tag) + 0.5 * ce(safe, short) + aux
        ev = -torch.where(hit.bool(), logp(v), logp(1 - v))
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return ((act * live).sum(2) + 0.065 * ev.sum((2, 3, 4)) + 0.38 * win).mean(1).sum()

    def predict(self, out, offset, live, op):
        law, safe, v, _, _, value = out
        return torch.cat([law.exp().flatten(2), safe.exp().flatten(2), v.flatten(2), value.sigmoid()[..., None]], -1)


def run(models, tests, dest, model, build=make):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    labels = task(z, v)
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
            assert pred.shape == (len(i), 471) and pred.min() >= 0 and np.isfinite(pred).all()
            a, b = pred[:, :220].reshape(-1, 2, 10, 11).transpose(1, 0, 2, 3)
            mask = z["live"][i][:, V] & z["live"][i][:, K]
            for p in (a, b):
                np.testing.assert_allclose(p.sum(2), 1, atol=2.0e-6)
                assert (p[:, :, :10].reshape(-1, 10, 2, 5).sum(2).reshape(-1, 50)[~mask] < 1.0e-7).all()
            if key != "direct":
                assert (b[:, :, :10] <= a[:, :, :10] + 1.0e-6).all()
                event = pred[:, 220:-1].reshape(-1, 10, 5, 5)
                assert (event <= 1 - a[:, :, 10, None, None] + 2.0e-6).all()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Reply)
