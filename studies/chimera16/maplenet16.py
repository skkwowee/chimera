"""Which targets matter for each player at this pause?

Learn two distributions per living player across the five opponents.
One predicts who that player will hurt first with a gun, the other
who will hurt that player first. Distinguish ticks 1..63 and 64..192
with no unique event as the eleventh outcome. An actor can have
both types of events. They need not match on reciprocal edges since
one actor may have already hit a different target. Messages weighted
by both distributions enter the Reed player embedding before team
and bomb pooling. Keep Cedar's current actor and objective inputs.
All predictors are development spectator estimates through pause.

Blank keeps individual encodings but no extra pair observations.
Implicit omits auxiliary source and target losses. Pure also omits
engagement, site and player tasks. Wrong exchanges observers, team
averages observations for each target, lag shifts the three samples
back half a second. Quiet removes extra cues and interactions, still
removes the new motion responses, alone removes ally support, glance
removes explicit rival-facing features and now repeats the final
sample. These controls only modify the new branch. Fixed uses uniform
pooling. Dead slots have only the outside alternative.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from cedarnet16 import create
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from islegrid16 import I, J
from maplegrid16 import FILE
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import Sequence, design
from torch import nn
from torch.nn import functional as F

MAIN = ("links", "blank", "implicit")
TEST = ("wrong", "team", "lag", "still", "quiet", "alone", "glance", "now", "fixed", "pure")


def path(s, k):
    return OUT / f"maplenet-{s}-{k}-local.npz"


def tokens(g, key):
    valid = g["valid"]
    x = g["grid"][:, :, :3] if key == "lag" else g["grid"][:, :, 1:]
    x = x.astype("f")
    if key == "blank":
        x[:] = 0
    if key == "now":
        x[:] = x[:, :, 2:3].copy()
    if key == "wrong":
        x = x[np.arange(len(x))[:, None], g["swap"]]
    if key == "team":
        q = x.reshape(-1, 2, 5, 5, 3, 32)
        n = valid.reshape(-1, 2, 5, 5).sum(2, keepdims=True)
        q[:] = q.sum(2, keepdims=True) / n.clip(min=1)[..., None, None]
    if key == "still":
        x[:, :, :, 16:24] = 0
    if key == "quiet":
        x[:, :, :, 8:16] = 0
        x[:, :, :, 19:] = 0
    if key == "alone":
        x[:, :, :, [24, 25, 26, 27, 30, 31]] = 0
    if key == "glance":
        x[:, :, :, [2, 4, 9, 28, 31]] = 0
    x *= valid[:, :, None, None]
    return x.reshape(len(x), 50, -1)


class Links(Sequence):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, "joint")

        def weight(a, b, scale):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (scale / a**0.5))

        self.edge = weight(96, 24, 1.5)
        self.players = weight(48, 48, 0.50)
        self.output = weight(24, 24, 0.50)
        self.feedback = weight(32, 24, 0.50)
        self.from_slot = tensor(I)
        self.to_slot = tensor(J)
        self.bias_edge = tensor([-6.0, -5.0, -6.0, -5.0])
        self.fixed = key == "fixed"
        self.supervise = key not in ("pure", "implicit")

    def communicate(self, z, i, v):
        n, b = i.shape
        own, opp = (v @ self.players).reshape(n, b, 10, 48).chunk(2, -1)
        h = (z["edges"][i].reshape(n, b * 50, 96) @ self.edge).reshape(n, b, 50, 24)
        h = F.silu(h + own[:, :, self.from_slot] + opp[:, :, self.to_slot])
        out = (h.reshape(n, b * 50, 24) @ self.output).reshape(n, b, 10, 5, 24)
        valid = z["valid"][i].reshape(n, b, 10, 5)
        logits = (out[..., :4] + self.bias_edge).masked_fill(~valid[..., None], -1e4)
        logits = logits.reshape(n, b, 10, 5, 2, 2).permute(0, 1, 2, 4, 5, 3).flatten(-2)
        logits = F.pad(logits, (0, 1))
        p = logits.softmax(-1)[..., :10].reshape(n, b, 10, 2, 2, 5).sum(4)
        if self.fixed:
            p = valid[..., None, :].float().expand_as(p) * 0.08
        pooled = (p @ out[..., 4:20]).flatten(-2).reshape(n, b * 10, 32)
        return pooled @ self.feedback, logits

    def forward(self, z, i):
        n, b = i.shape
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-5, 5)
        ctx = ((z["ctx"][i] - z["mu"]) * z["std"]).clamp(-5, 5)
        live = z["live"][i]
        v = F.silu(x.reshape(n, b * 10, -1) @ self.enc + self.b)
        v = F.dropout(v, p=0.14, training=self.training)
        correction, edges = self.communicate(z, i, v)
        a = F.silu(v @ self.act + correction).reshape(n, b, 10, 24) * live[..., None]
        team = a.reshape(n, b, 2, 5, 24).sum(3).reshape(n, b, 48)
        team = torch.cat([team * 0.45, (a * z["carry"][i, ..., None]).sum(2)], 2)
        u = a.reshape(n, b * 10, 24) @ self.aux
        if not self.solo:
            u = (u.reshape(n, b, 10, 16) + (team @ self.msg)[:, :, None]).reshape(n, b * 10, 16)
        actor = (F.silu(u) @ self.local).reshape(n, b, 10, 8) + self.local0
        state = torch.cat([team, ctx], 2)
        g = F.dropout(F.silu(state @ self.core + self.c), p=0.20, training=self.training)
        out = g @ self.out + self.d
        left = z["left"][i]
        fight = out[:, :, :5] + self.fight0
        site = out[:, :, 5:12] + self.site0
        site = site.masked_fill((left <= 5)[..., None] & self.site_open, -1e4)
        site = site[:, :, None, :] + self.fs[:, None]
        direct = out[:, :, 12:18] + self.value0
        tail = out[:, :, 18:24] + self.value0
        block = (left <= 15)[..., None] & self.play
        direct = direct.masked_fill(block, -1e4)
        tail = tail.masked_fill(block, -1e4)
        if not self.coarse:
            detail = F.pad(out[:, :, 24:], (0, 1))[:, :, self.index]
            fight = (fight[:, :, self.group] + detail + self.prior).masked_fill(~z["possible"][i], -1e4)
            site = site[:, :, self.group]
            if self.full:
                site = site + self.branch_site[:, None]
        return actor, fight, site, direct, tail, edges

    def price(self):
        if self.coarse:
            return self.fy
        shared = self.fy[:, self.group]
        return shared + self.branch_pay if self.full else shared

    def train_loss(self, z, y, i, row, col, pure):
        a, f, s, d, v, edges = self(z, i)

        def ce(raw, target):
            return -F.log_softmax(raw, -1).gather(-1, target[..., None]).squeeze(-1)

        target = y["target"][i]
        main = ce(d, target)
        if not pure:
            seen = y["known"][i]
            j, k = y["fight"][i], y["site"][i]
            nxt = (v + self.price()[row, j] + self.sy[row, k]).masked_fill(~self.allowed[k], -1e4)
            follow = ce(s[row, col, j], k) + ce(nxt, target)
            personal = F.binary_cross_entropy_with_logits(a, y["aux"][i], reduction="none")
            base = personal[:, :, :, :4].sum(3)
            if self.extend:
                base = base + 0.6 * personal[:, :, :, 4:].sum(3)
            aux = (base * z["live"][i]).sum(2)
            main = main + ce(f, j) * 0.55 + seen * (follow + 0.20 * aux)
        if self.supervise:
            main = main + 0.20 * ce(edges, y["label"][i]).sum((2, 3))
        return (main * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        a, f, s, d, v, edges = self(z, i)
        cond = (v[:, :, None, None] + self.price()[:, None, :, None] + self.sy[:, None, None]).masked_fill(
            ~self.allowed, -1e4
        )
        q = f.softmax(-1)
        joint = q[..., None] * s.softmax(-1)
        chain = (joint[..., None] * cond.softmax(-1)).sum(2)
        return dict(
            edges=edges.softmax(-1),
            actor=a.sigmoid() * z["live"][i, ..., None],
            site=joint.sum(2),
            fight=q,
            direct=d.softmax(-1),
            chain=chain,
            byfight=(s.softmax(-1)[..., None] * cond.softmax(-1)).sum(3),
        )


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Links(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.07, fused=True)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    for i in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        loss = net.train_loss(z, y, i, row, col, key.startswith("pure"))
        loss.backward()
        opt.step()
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    net.eval()
    with torch.no_grad():
        parts = [net.predict(z, i) for i in held.split(64, 1)]
        return {
            k: torch.cat([u[k] for u in parts], 1)[loc][back].cpu().numpy()
            for k in parts[0]
            if not key.startswith("pure") or k == "direct"
        }


def run(z, a, c, g, s, key):
    start = time.monotonic()
    base = np.concatenate([z["base"], c["main"]], 2)
    prep = setup(design(dict(z, base=base), a, "joint"), "joint", s)
    prep[2].update(possible=tensor(a["possible"]), edges=tensor(tokens(g, key)), valid=tensor(g["valid"]))
    prep[3].update(fight=tensor(z["code"]), label=tensor(g["label"]))
    use = prep[1].any(0)
    pred = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.mean([p[k] for p in pred], 0) for k in pred[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k != "actor":
            np.testing.assert_allclose(v.sum((1, 2) if k == "chain" else -1), 1, atol=1e-6)
    if not key.startswith("pure"):
        np.testing.assert_allclose(out["chain"].sum(2), out["site"], atol=1e-6)
        assert not out["actor"][~z["live"][use]].any()
        assert not out["fight"][~a["possible"][use]].any()
        assert not (out["edges"][..., :10].reshape(-1, 10, 2, 2, 5) * ~g["valid"][use].reshape(-1, 10, 1, 1, 5)).any()
        if key == "implicit":
            del out["edges"]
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
