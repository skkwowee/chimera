"""Willowfin. Predict every player's first lethal exchange, at impact.

Primary strict development comparison. Players outside the two involved
in the initial wound. Predict the other participant and direction of
their first opposing firearm kill or death, at +64..192 ticks. Include
a null for earlier, tied and absent events. Compare a conditional late
forecast to direct prediction of the same 21 joint early/late/none
outcomes. Only labels in training specify early or late.

Predict first opposing gun HP exchange as well as the next shot or
wound, death by two seconds and a four-way follow-through after the
player's first kill (live, die, traded, no kill first). Forecast trade
conditionally on a kill and also directly. Two rounds of communication
let one opponent's danger affect other matchups. No individual IDs,
future actions or realized durations enter the forecast. Refit every
model and fold from scratch. Use spectator state through impact.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F
from viburnumstart16 import EARLY, SPLITS, align, inputs, splits, targets
from willowfinbank16 import BANK, FILE, REV, START, K, V

STEPS, BATCH = 139, 40
MAIN = ("branch", "direct", "local", "line")
TEST = ("still", "peer", "wrong", "team", "nogun", "nostep", "nosound", "old", "bare", "plain")


def path(s, key):
    return OUT / f"willowfinnet-{s}-{key}-local.npz"


def features(t, u, b, key):
    v = align(t)
    if key == "old":
        sig = v["signal"].copy()
        sig[:, :, 4:] = sig[:, :, 2:4]
        sig[:, :, 2:4] = 0
        v["signal"] = sig
    x, edge, z, live, op = inputs(v, u, u["info"], key)
    nav = b["nav"].copy()
    if key in ("line", "bare", "still", "peer"):
        nav.fill(0)
    return x, torch.cat([edge, tensor(nav), tensor(nav[:, REV])], -1), z, live, op


def code(role, lag):
    return np.where(role == 10, 20, role + 10 * (lag >= 64))


def labels(t, b, h):
    actor = np.stack([code(b["role"], b["lag"]), code(b["actor"], b["touch"]), targets(t, h, True)[..., 0]], -1)
    end = np.stack([np.where((b["role"] >= 5) & (b["role"] < 10), b["fate"], 3), t["dt"] <= 128], -1)
    return tensor(t["won"]), tensor(actor), tensor(end)


class Exchange(nn.Module):
    def __init__(self, n, da, de, dz, key):
        super().__init__()
        self.key = key

        def w(a, b, s=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (s / a**0.5))

        self.player = w(da, 32)
        self.prior = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.pair = w(de, 32)
        self.sender = w(32, 32, 0.75)
        self.receiver = w(32, 32, 0.75)
        self.update = w(32, 32, 0.65)
        self.effect = w(32, 32, 0.65)
        self.merge = w(32, 32, 0.7)
        self.events = w(32, 8, 0.32)
        self.squad = w(64, 24, 0.7)
        self.finish = w(24, 10, 0.3)
        self.round = w(48, 16, 0.65)
        self.board = w(dz, 16, 0.6)
        self.out = w(16, 1, 0.2)
        self.dv = tensor(V)
        self.dk = tensor(K)

    def forward(self, x, e, z, live, op, offset):
        return self.encode(x, e, z, live, op, offset)[0]

    def encode(self, x, e, z, live, op, offset):
        n, m = x.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.player + self.prior), 0.16, self.training)

        def send(a, w, i):
            return (a @ w).view(n, m, 10, 32).index_select(2, i).flatten(1, 2)

        def pool(h):
            q = h.view(n, m, 10, 5, 32).masked_fill(~op.view(n, m, 10, 5, 1), -1.0e4)
            return (q.amax(3) * live[..., None]).flatten(1, 2)

        msg = e.flatten(1, 2) @ self.pair + send(a, self.sender, self.dv) + send(a, self.receiver, self.dk)
        h = F.dropout(F.silu(msg), 0.14, self.training)
        g = pool(h)
        if self.key == "local":
            g = g * 0
        delta = h @ self.merge + send(g, self.update, self.dv) + send(g, self.effect, self.dk)
        h = h + F.silu(delta)
        actor = F.silu(torch.cat([a, pool(h)], -1) @ self.squad) * live.view(n, m * 10, 1)
        unit = (actor @ self.finish).view(n, m, 10, 10)
        board = actor.view(n, m, 2, 5, 24).sum(3).flatten(2)
        win = offset[..., 0] + (F.silu(board @ self.round + z @ self.board) @ self.out).squeeze(-1)
        logits = (h @ self.events).view(n, m, 50, 8).masked_fill(~op[..., None], -1.0e4)
        q = logits.view(n, m, 10, 5, 2, 2, 2).permute(0, 1, 2, 4, 5, 6, 3).flatten(-2) - 3.8
        if self.key == "direct":
            law = F.pad(q.flatten(-2), (0, 1)).log_softmax(-1)
        else:
            early, late = F.pad(q, (0, 1)).log_softmax(-1).unbind(-2)
            law = torch.cat([early[..., :10], early[..., 10:] + late], -1)
        return (law, unit, win), h, actor

    def loss(self, out, y, actor, hit, live, op):
        law, unit, win = out

        def ce(x, k):
            return -x.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        gun, hp = (-law.gather(-1, actor[..., :2, None]).squeeze(-1)).unbind(-1)
        turn = ce(unit[..., :3], actor[..., 2])
        mark = hit[..., 0]
        fade = ce(unit[..., 3:6], mark.clamp_max(2)) * (mark < 3)
        fate = ce(F.pad(unit[..., 6:9] - 2.8, (0, 1)), mark)
        death = F.binary_cross_entropy_with_logits(unit[..., 9] - 2.3, hit[..., 1].float(), reduction="none")
        value = F.binary_cross_entropy_with_logits(win, y.float(), reduction="none")
        aux = 0.52 * hp + 0.46 * turn + 0.48 * fade + 0.26 * fate + 0.45 * death
        if self.key == "plain":
            aux = aux * 0
        return (((gun + aux) * live).sum(2) + 0.38 * value).mean(1).sum()

    def predict(self, out, offset, live, op):
        law, unit, win = out
        chance = law.exp()
        kill = chance[..., 0, 5:10].sum(-1) + chance[..., 0, 15:20].sum(-1)
        fate = torch.cat([kill[..., None] * unit[..., 3:6].softmax(-1), 1 - kill[..., None]], -1)
        direct = F.pad(unit[..., 6:9] - 2.8, (0, 1)).softmax(-1)
        pred = torch.cat(
            [chance.flatten(-2), unit[..., :3].softmax(-1), fate, direct, (unit[..., 9:10] - 2.3).sigmoid()], -1
        )
        return torch.cat([(pred * live[..., None]).flatten(2), win.sigmoid()[..., None]], -1)


def fit(args, target, prior, split, key, seed, *, perturb=None, model_type=Exchange):
    x, e, z, live, op = args
    y, actor, hit = target
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    xm, xs = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * op).flatten(1))
    zm, zs = standard(z, w)
    model = model_type(n, x.shape[-1], e.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.2, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    row = torch.arange(n, device=DEVICE)[:, None]

    def run(k):
        return model(
            ((x[k] - xm[:, :, None]) * xs[:, :, None]).clamp(-4, 4),
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4),
            ((z[k] - zm) * zs).clamp(-4, 4),
            live[k],
            op[k],
            prior[row, k],
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), y[k], actor[k], hit[k], live[k], op[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])

        def evaluate():
            result = [model.predict(run(k), prior[row, k], live[k], op[k]) for k in idx.split(40, 1)]
            return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]

        base = evaluate()
        if perturb is None:
            return base
        out = [base]
        for counter in perturb:
            e = counter
            out.append(evaluate())
        return torch.stack(out)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(START) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    for data in (u, h, b):
        np.testing.assert_array_equal(data["e"], t["e"])
    d = development()[0]
    target = labels(t, b, h)
    for s in (*SPLITS, "clean"):
        split = splits(d, t, s)
        prior = tensor(u[s])
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            args = features(t, u, b, key)
            p = torch.stack([fit(args, target, prior, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert p.shape == (len(t["r"]), 541) and np.isfinite(p).all()
            q = p[:, :-1].reshape(-1, 10, 54)
            live = t["alive"][:, :, 0]
            assert not q[~live].any()
            for a, c in [(0, 21), (21, 42), (42, 45), (45, 49), (49, 53)]:
                np.testing.assert_allclose(q[:, :, a:c].sum(-1), live, atol=2.0e-6)
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
