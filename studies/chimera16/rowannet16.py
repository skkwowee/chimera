"""Which attacker is carrying C4 and who can support them at +5s?

Train per-player location and mortality distributions on all ten
players for continued preplant play. The carrier competes with four
possible teammates or a loose item. Use the carrier's site probability
and other Ts' reach to form separate soft priors for arrival alone
and arrival with a teammate. Reweight these with learned logits.
For joint forecasts sum over 29 first gun kill, trade and survival
states, then seven site outcomes, before evaluating 15s resolution
and eventual winner. No future inputs. All panels are development.

Direct keeps the same actor tasks but omits fight and continuation
loss. Plain disables the distributional link from location to site.
Ground omits extra marker geometry and prior. Wrong, fixed and stale
change only marker motion. Peer rotates the directional destination
features. Quiet, swap and lag alter selected Oak and Pine histories.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from aspennet16 import paths
from cedarnet16 import create
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import Sequence, design
from rowangrid16 import FILE
from torch import nn
from torch.nn import functional as F

MAIN = ("joint", "direct", "plain")
TEST = ("ground", "fixed", "stale", "wrong", "peer", "quiet", "swap", "lag")


def path(s, k):
    return OUT / f"rowannet-{s}-{k}-local.npz"


class Relay(Sequence):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, "joint")
        self.key = key

        def init(*dims):
            return nn.Parameter(torch.zeros(n, *dims, device=DEVICE))

        self.band = init(16, 6)
        self.near = init(40, 6)
        self.roles = init(16, 6)
        self.global_ = init(64, 7)
        self.link = init(29, 7)
        self.dist0 = tensor([-3.0, -3.0, -3.0, -3.0, 0.0, -2.5])
        self.eye = tensor(np.eye(5, dtype=bool))
        self.index0 = tensor([0.0, 0.0, 0.0, 0.0, -2.6, -2.8, -4.4])
        self.role0 = tensor([0.0, -0.95, -0.35])
        self.free = tensor(np.arange(7) < 4)
        self.pair = tensor(np.arange(7) == 3)

    def forward(self, z, i):
        n, b = i.shape
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-5, 5)
        ctx = ((z["ctx"][i] - z["mu"]) * z["std"]).clamp(-5, 5)
        live = z["live"][i]
        v = F.dropout(F.silu(x.reshape(n, b * 10, -1) @ self.enc + self.b), p=0.14, training=self.training)
        a = F.silu(v @ self.act).reshape(n, b, 10, 24) * live[..., None]
        t = a.reshape(n, b, 2, 5, 24).sum(3).reshape(n, b, 48)
        team = torch.cat([t * 0.45, (a * z["carry"][i, ..., None]).sum(2)], 2)
        u = a.reshape(n, b * 10, 24) @ self.aux
        if not self.solo:
            u = (u.reshape(n, b, 10, 16) + (team @ self.msg)[:, :, None]).reshape(n, b * 10, 16)
        u = F.silu(u)
        actor = (u @ self.local).reshape(n, b, 10, 8) + self.local0

        band = (u @ self.band + z["nav"][i].reshape(n, b * 10, -1) @ self.near).reshape(n, b, 10, 6) + self.dist0
        lead = (u @ self.roles).reshape(n, b, 10, 6)[:, :, :5]
        attackers = live[:, :, :5]
        valid = attackers > 0
        available = valid[:, :, None] & ~self.eye
        carried = z["carry"][i, ..., :5]
        loose = z["loose"][i]
        access = z["access"][i]
        pickup = lead[:, :, :, 0] + access
        pickup = pickup.masked_fill(~valid, -1e4)
        # Conditional on some T having the C4, start with the current
        # holder or, if loose, the race to the last release position.
        chance = lead[:, :, :, 1] + torch.where(loose[:, :, None], pickup, 4 * carried)
        chance = chance.masked_fill(~valid, -1e4)
        take = F.log_softmax(chance, -1)
        raw = lead[:, :, :, 2:5] + self.role0
        if self.key != "plain":
            p = band[:, :, :5].softmax(-1)
            reach = p[:, :, :, :4].sum(3) * attackers
            alone = (1 - reach[:, :, None]).masked_fill(~available, 1.0).prod(3)
            near = reach / (1 - p[:, :, :, 5]).clamp_min(0.001)
            share = torch.stack([1 - near, near * alone, near * (1 - alone)], 3)
            raw = raw + share.clamp_min(0.00001).log() - self.role0
        holder = take[..., None] + F.log_softmax(raw, -1)
        who = holder.transpose(2, 3)
        assist = lead[:, :, :, 5]
        if self.key != "plain":
            assist = assist + reach.clamp_min(1.0e-5).log()
        help_ = assist[:, :, None].masked_fill(~available, -1e4)
        position = F.dropout(F.silu(torch.cat([team, ctx], 2) @ self.core + self.c), p=0.2, training=self.training)
        out = position @ self.out + self.d
        left = z["left"][i]
        fight = out[:, :, :5] + self.fight0
        detail = F.pad(out[:, :, 24:], (0, 1))[:, :, self.index]
        fight = (fight[:, :, self.group] + detail + self.prior).masked_fill(~z["possible"][i], -1e4)

        state = position @ self.global_ + self.index0
        carried_mass = holder.logsumexp(2)
        state = torch.cat(
            [
                state[:, :, :1] + torch.where(loose, 1.0, -3.0)[:, :, None],
                state[:, :, 1:4] + carried_mass,
                state[:, :, 4:],
            ],
            2,
        )
        state = state.masked_fill((left <= 5)[..., None] & self.free, -1e4)
        state = state.masked_fill((attackers.sum(2) < 2)[..., None] & self.pair, -1e4)
        if self.key != "direct":
            state = state[:, :, None] + self.link[:, None]
        block = (left <= 15)[..., None] & self.play
        head = (out[:, :, 12:18] + self.value0).masked_fill(block, -1e4)
        tail = (out[:, :, 18:24] + self.value0).masked_fill(block, -1e4)
        pick = torch.cat([pickup, out[:, :, 5:6]], 2)
        return actor, fight, state, who, help_, head, tail, band, pick

    def loss(self, z, y, i, row, col):
        actor, f, s, q, h, d, v, band, pick = self(z, i)

        def ce(p, y):
            return -F.log_softmax(p, -1).gather(-1, y[..., None]).squeeze(-1)

        target = y["target"][i]
        total = ce(d, target) + 0.6 * ce(pick, y["first"][i]) * z["loose"][i]
        seen = y["known"][i]
        j = y["fight"][i]
        k = y["state"][i]
        owner = y["holder"][i]
        choice = ce(q[row, col, (k - 1).clamp(0, 2)], owner.clamp(max=4)) * (owner < 5)
        helper = ce(h[row, col, owner.clamp(max=4)], y["partner"][i].clamp(max=4)) * (k == 3)
        extra = choice + helper
        if self.key != "direct":
            nxt = (v + self.price()[row, j] + self.sy[row, k]).masked_fill(~self.allowed[k], -1e4)
            extra = extra + ce(nxt, target) + ce(s[row, col, j], k)
            total = total + 0.55 * ce(f, j)
        else:
            extra = extra + ce(s, k)
        t = F.binary_cross_entropy_with_logits(actor, y["aux"][i], reduction="none")
        spatial = ce(band, y["band"][i]) * (k < 4)[:, :, None]
        personal = (t[:, :, :, :4].sum(3) + 0.6 * t[:, :, :, 4:].sum(3) + 0.8 * spatial) * z["live"][i]
        total = total + seen * (extra + 0.2 * personal.sum(2))
        return (total * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        actor, f, s, q, h, d, v, band, pick = self(z, i)
        result = dict(direct=d.softmax(-1), band=band.softmax(-1), pickup=pick.softmax(-1))
        if self.key != "direct":
            conditional = (
                (v[:, :, None, None] + self.price()[:, None, :, None] + self.sy[:, None, None])
                .masked_fill(~self.allowed, -1e4)
                .softmax(-1)
            )
            site = s.softmax(-1)
            fight = f.softmax(-1)
            joint = fight[..., None] * site
            status = joint.sum(2)
            byfight = (site[..., None] * conditional).sum(3)
            result.update(fight=fight, byfight=byfight, chain=(fight[..., None] * byfight).sum(2))
        else:
            status = s.softmax(-1)
        who = q.softmax(-1) * status[:, :, 1:4, None]
        pair = h.softmax(-1) * who[:, :, 2, :, None]
        return dict(result, state=status, who=who, pair=pair, actor=actor.sigmoid() * z["live"][i, ..., None])


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Relay(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.07, fused=True)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    for i in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        loss = net.loss(z, y, i, row, col)
        loss.backward()
        opt.step()
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    net.eval()
    with torch.no_grad():
        parts = [net.predict(z, i) for i in held.split(64, 1)]
        return {k: torch.cat([u[k] for u in parts], 1)[loc][back].cpu().numpy() for k in parts[0]}


def run(z, a, c, g, s, key):
    start = time.monotonic()
    route, _ = paths(z, c, key)
    extra = g[key if key in ("wrong", "fixed", "stale") else "main"] * (key != "ground")
    nav = np.concatenate([route, c["main"][:, :, 8:16]], 2)
    access = (-g["gap"][:, :5] / 280).clip(-6, 0) * (key != "ground") + 1.0
    base = np.concatenate([z["base"], c["main"], route, extra], 2)
    caution = key if key in ("lag", "quiet", "swap") else "joint"
    prep = setup(design(dict(z, base=base), a, caution), caution, s)
    prep[2].update(possible=tensor(a["possible"]), loose=tensor(g["loose"]), access=tensor(access), nav=tensor(nav))
    prep[3].update(
        fight=tensor(z["code"]), **{k: tensor(g[k]) for k in ("first", "band", "state", "holder", "partner")}
    )
    use = prep[1].any(0)
    pred = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.mean([p[k] for p in pred], 0) for k in pred[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k not in ("actor", "who", "pair"):
            np.testing.assert_allclose(v.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(out["who"].sum(2), out["state"][:, 1:4], atol=1e-6)
    np.testing.assert_allclose(out["pair"].sum(2), out["who"][:, 2], atol=1e-6)
    dead = ~z["live"][use, :5]
    assert not out["who"].sum(1)[dead].any() and not out["pair"].sum(1)[dead].any()
    assert not np.trace(out["pair"], axis1=1, axis2=2).any()
    assert not out["pickup"][:, :5][dead].any()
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
    z, a, c = create()
    with np.load(FILE) as f:
        g = dict(f)
    np.testing.assert_array_equal(z["r"], g["r"])
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            run(z, a, c, g, s, key)
