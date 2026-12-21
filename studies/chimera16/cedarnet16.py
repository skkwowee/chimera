"""Train a distribution over defender survival, site coverage and value.

All 10 player embeddings contribute to each site forecast. Compare the
29 fight states and eight cover outcomes at +5 seconds with direct
supervision of the latter, and a structural prior linking predicted
individual reach and death to coverage. States 1 and 3 have a second
stage selecting the replacement among all other living CTs. There are
separate logits for replacement depending on whether the initial
defender lives. Do not reveal the observed actor or path. Aggregate
over all 232 branches for 15-second resolution and winner estimates.

Joint uses learned interactions, link adds the soft occupancy prior,
direct removes supervision for fight and the conditional value chain.
Pure trains only the direct resolution logits. Blank retains the
incumbent indicator but zeros the extra replacement inputs. Fixed,
prior and rotate alter recent access change. Other rotates projected
pressure. Reverse reverses incoming motion. Quiet, swap and lag vary
the Oak and Pine cue histories. Solo isolates local actor heads.
Clock and round change sample weights. All panels are development.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from cedargrid16 import FILE
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import Sequence, design
from torch import nn
from torch.nn import functional as F
from wakenet16 import features, inputs

MAIN = ("joint", "link", "direct")
TEST = (
    "blank",
    "fixed",
    "prior",
    "rotate",
    "other",
    "reverse",
    "quiet",
    "swap",
    "lag",
    "solo",
    "clock",
    "round",
    "pure",
)


def path(s, k):
    return OUT / f"cedarnet-{s}-{k}-local.npz"


def create():
    z, a, b = inputs()
    with np.load(OUT / "wakeroute-local.npz") as f:
        from wakenet16 import access

        np.testing.assert_array_equal(z["r"], f["r"])
        b["site"] = access(z, f["dist"])
    z = features(z, b, "joint")
    with np.load(FILE) as f:
        c = dict(f)
    for k in ("r", "live"):
        np.testing.assert_array_equal(c[k], z[k])
    return z, a, c


class Cover(Sequence):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, "solo" if key == "solo" else "joint")
        self.key = key

        def init(*dims):
            return nn.Parameter(torch.zeros(n, *dims, device=DEVICE))

        self.link = init(29, 8)
        self.income = init(8, 6)
        self.place = init(16, 2)
        self.status = init(64, 8)
        self.offset = tensor([0.0, -1.8, -0.45, -3.6, -2.4, -2.6, -2.8, -4.4])
        self.permit = torch.cat([self.allowed[:1], self.allowed], 0)
        self.coverage = tensor(np.arange(8) < 5)

    def forward(self, z, i):
        n, b = i.shape
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-5, 5)
        ctx = ((z["ctx"][i] - z["mu"]) * z["std"]).clamp(-5, 5)
        live = z["live"][i]
        held = z["anchor"][i]
        v = F.dropout(F.silu(x.reshape(n, b * 10, -1) @ self.enc + self.b), p=0.14, training=self.training)
        a = F.silu(v @ self.act).reshape(n, b, 10, 24) * live[..., None]
        t = a.reshape(n, b, 2, 5, 24).sum(3).reshape(n, b, 48)
        team = torch.cat([t * 0.45, (a * z["carry"][i, ..., None]).sum(2)], 2)
        u = a.reshape(n, b * 10, 24) @ self.aux
        if not self.solo:
            u = (u.reshape(n, b, 10, 16) + (team @ self.msg)[:, :, None]).reshape(n, b * 10, 16)
        u = F.silu(u)
        actor = (u @ self.local).reshape(n, b, 10, 8) + self.local0
        peers = (live[:, :, 5:] > 0) & ~held[:, :, 5:]
        sub = (u @ self.place).reshape(n, b, 10, 2)[:, :, 5:].transpose(2, 3)
        position = F.dropout(F.silu(torch.cat([team, ctx], 2) @ self.core + self.c), p=0.2, training=self.training)
        out = position @ self.out + self.d
        left = z["left"][i]
        fight = out[:, :, :5] + self.fight0
        detail = F.pad(out[:, :, 24:], (0, 1))[:, :, self.index]
        fight = (fight[:, :, self.group] + detail + self.prior).masked_fill(~z["possible"][i], -1e4)
        state = position @ self.status + self.offset
        if self.key == "link":
            # Estimate at least one other CT nearby, keeping the five
            # current-play categories normalized after adding the prior.
            reach = actor[:, :, 5:, 0].sigmoid()
            die = actor[:, :, 5:, 1].sigmoid()
            near = (reach * held[:, :, 5:]).sum(2)
            loss = (die * held[:, :, 5:]).sum(2)
            rest = (1 - near - loss).clamp_min(0.005)
            none = (1 - reach * peers).prod(2)
            part = torch.stack([near, rest * (1 - none), rest * none, loss * (1 - none), loss * none], 2)
            early = state[:, :, :5]
            shift = early + 0.65 * part.clamp_min(0.0005).log()
            state = torch.cat(
                [shift + early.logsumexp(-1, keepdim=True) - shift.logsumexp(-1, keepdim=True), state[:, :, 5:]], 2
            )
            sub = sub + 0.65 * reach.clamp_min(1e-5).log()[:, :, None]
        sub = sub.masked_fill(~peers[:, :, None], -1e4)
        state = state.masked_fill((left <= 5)[..., None] & self.coverage, -1e4)
        state = state.masked_fill(~peers.any(2, keepdim=True) & self.backup, -1e4)
        if self.key != "direct":
            state = state[:, :, None] + self.link[:, None]
        block = (left <= 15)[..., None] & self.play
        head = (out[:, :, 12:18] + self.value0).masked_fill(block, -1e4)
        tail = (out[:, :, 18:24] + self.value0).masked_fill(block, -1e4)
        return actor, fight, state, sub, head, tail

    def loss(self, z, y, i, row, col):
        actor, f, s, q, d, v = self(z, i)

        def ce(p, y):
            return -F.log_softmax(p, -1).gather(-1, y[..., None]).squeeze(-1)

        target = y["target"][i]
        total = ce(d, target)
        if self.key != "pure":
            seen = y["known"][i]
            j = y["fight"][i]
            k = y["state"][i]
            selected = (k == 1) | (k == 3)
            take = q[row, col, (k == 3).long()]
            extra = ce(take, y["slot"][i].clamp(max=4)) * selected
            if self.key != "direct":
                nxt = (v + self.price()[row, j] + self.income[row, k]).masked_fill(~self.permit[k], -1e4)
                extra = extra + ce(nxt, target) + ce(s[row, col, j], k)
                total = total + 0.55 * ce(f, j)
            else:
                extra = extra + ce(s, k)
            t = F.binary_cross_entropy_with_logits(actor, y["aux"][i], reduction="none")
            personal = (t[:, :, :, :4].sum(3) + 0.6 * t[:, :, :, 4:].sum(3)) * z["live"][i]
            total = total + seen * (extra + 0.2 * personal.sum(2))
        return (total * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        actor, f, s, sub, d, v = self(z, i)
        result = dict(direct=d.softmax(-1))
        if self.key == "pure":
            return result
        if self.key != "direct":
            conditional = (
                (v[:, :, None, None] + self.price()[:, None, :, None] + self.income[:, None, None])
                .masked_fill(~self.permit, -1e4)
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
        who = sub.softmax(-1) * status[:, :, [1, 3], None]
        spots = who.sum(2) + status[:, :, :1] * z["anchor"][i, ..., 5:]
        return dict(result, state=status, who=who, spots=spots, actor=actor.sigmoid() * z["live"][i, ..., None])


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Cover(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    net.backup = tensor(np.isin(np.arange(8), [1, 3, 4]))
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


def run(z, a, c, s, key):
    start = time.monotonic()
    feature = c[key if key in ("fixed", "prior", "rotate", "other", "reverse", "safe", "blank") else "main"]
    base = np.concatenate([z["base"], feature, c["anchor"][..., None].astype("f")], 2)
    prep = setup(design(dict(z, base=base), a, key), key, s)
    prep[2].update(possible=tensor(a["possible"]), anchor=tensor(c["anchor"]))
    prep[3].update(state=tensor(c["state"]), slot=tensor(c["slot"]), fight=tensor(z["code"]))
    use = prep[1].any(0)
    pred = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.mean([p[k] for p in pred], 0) for k in pred[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k not in ("actor", "who", "spots"):
            np.testing.assert_allclose(v.sum(-1), 1, atol=1e-6)
    if key != "pure":
        np.testing.assert_allclose(out["who"].sum(2), out["state"][:, [1, 3]], atol=1e-6)
        np.testing.assert_allclose(out["spots"].sum(1), out["state"][:, [0, 1, 3]].sum(1), atol=1e-6)
        assert not out["who"].sum(1)[c["anchor"][use, 5:]].any()
        assert not out["spots"][~z["live"][use, 5:]].any()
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
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            run(z, a, c, s, key)
