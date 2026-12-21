"""Two linked directed gun kills from one preplant pause. Development only.

A shared neural encoder scores the first kill and damage. For each
hypothetical first shooter, victim and time bin, the second head compares
all legal shooters and targets from that same pause. The query and key
embeddings, same-side and same-shooter bonuses and exposure of the first
shooter modify the second scores. Compete within and beyond two seconds of
the opening kill against no unique second kill. Tied clocks follow islegrid.

An additional head estimates death of the first shooter by five seconds
when they are not the second gun victim. Use separate probabilities for
no second kill, same side and other reversal. Death is certain if they
are the second victim. Integrate all branches for each seed at inference.
Observed first kills enter only the conditional losses and diagnostics.

'uncoupled' drops the learned query/key product. 'plain' also drops the
side and actor terms, retaining timing, the outside option and legality.
'flat' withholds the first clock from reply and residual mortality.
'detached' trains only on the second kill and residual mortality. Other
controls inherited from havennet. 'clock' fits uniform pauses, the rest
fit reciprocal round lengths. Model weights and scaling are fold-specific.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from havennet16 import Race, pack
from history16 import OUT
from keelnet16 import DEATH, SPLITS, I, J, read, scheme
from keelnet16 import path as old
from torch import nn
from torch.nn import functional as F
from volleygrid16 import LEGAL

MAIN = ("linked", "clock", "plain")
TEST = ("uncoupled", "flat", "wrong", "back", "single", "quiet", "detached", "peer")
STEPS = 200
SIZE = 64
SIDE = I[:, None] // 5 == I // 5
SAME = I[:, None] == I
DIES = I[:, None] == J


def path(split, key):
    return OUT / f"larchnet-{split}-{key}-local.npz"


class Relay(Race):
    def __init__(self, n, width, key):
        super().__init__(n, width, key != "single")
        self.key = key
        self.head = nn.Parameter(torch.randn(n, 16, 48, device=DEVICE) * 0.044)
        self.register_buffer("bias2", tensor([-6.0, -5.0, -5.7, -5.2]))
        self.register_buffer("base", tensor([[-5.0, -5.5], [-5.0, -6.4]]))
        self.register_buffer("grade", tensor(np.stack([SIDE, SAME, DIES], 2).astype("f")))
        self.register_buffer("legal", tensor(LEGAL))
        self.register_buffer("prior_down", tensor([-4.0, -3.0, -3.0]))
        self.register_buffer("plus", tensor([0.0, 1.0, 1.0]))

    def forward(self, x, live):
        n, m = live.shape[:2]
        h = F.silu(x.view(n, m * 50, -1) @ self.enc + self.bias)
        h = F.dropout(h, p=0.17, training=self.training) * live.reshape(n, m * 50, 1)
        v = h @ self.local
        if self.interact:
            e = h.view(n, m * 2, 5, 5, 32)
            a = e.sum(3).view(n, m * 10, 32) @ self.left
            b = e.sum(2).view(n, m * 10, 32) @ self.right
            v = (v.view(n, m * 2, 5, 5, 16) + 0.5 * (a.view(n, m * 2, 5, 1, 16) + b.view(n, m * 2, 1, 5, 16))).view(
                n, m * 50, 16
            )
        return (F.silu(v) @ self.head).reshape(n, m, 50, 48)

    def next(self, q, k, i, t, live):
        # q is [batch, hypothesized opener, hidden]. k covers all 50 responses.
        b, h = q.shape[:2]
        if self.key == "flat":
            t = torch.ones_like(t)
        take = F.one_hot(t, 2).to(q.dtype)
        adjust = (take.unsqueeze(-1) * q[..., 4:14].reshape(b, h, 2, 5)).sum(2)
        term = adjust[..., :3] + self.plus
        if self.key == "plain":
            term = term * 0
        shared = (self.grade[i] * term[:, :, None]).sum(-1)
        if self.key not in ("plain", "uncoupled"):
            shared = shared + torch.bmm(q[..., 16:24], k[..., 24:32].transpose(1, 2)) * 0.5
        offset = adjust[..., 3:5] + self.base[t]
        raw = k[:, None, :, 14:16] + offset[:, :, None, :] + shared[:, :, :, None]
        valid = self.legal[i] & live[:, None, :]
        logits = F.pad(raw.masked_fill(~valid[:, :, :, None], -1e4).flatten(-2), (0, 1))
        down = (q[..., 32:38].reshape(b, h, 2, 3) * take.unsqueeze(-1)).sum(2) + self.prior_down
        return logits, down


def truth(z):
    a, _, b = z["pos"].T
    t = (z["delay"][:, 0] >= 64).astype(int)
    u = (z["delay"][:, 2] - z["delay"][:, 0] > 128).astype(int)
    second = np.where(b == 50, 100, b * 2 + u)
    first = a < 50
    ix = np.minimum(a, 49)
    j = np.minimum(b, 49)
    assert LEGAL[ix[b < 50], j[b < 50]].all()
    died = (b < 50) & DIES[ix, j]
    np.testing.assert_array_equal(died & (u == 0), z["reply"] == 2)
    residual = first & ~died
    which = np.where(b == 50, 0, 1 + (~SIDE[ix, j]).astype(int))
    return tuple(map(tensor, [ix, t, second, first, residual, which, DEATH[z["outcome"]].astype("f")]))


def one(data, key, seed):
    (tr, te, x, active, mu, scale, y, _), labels, importance = data
    ix, t, second, first, residual, which, fallen = labels
    torch.manual_seed(seed)
    n = len(tr)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    row = tensor(np.arange(n))[:, None]
    local = tensor(np.arange(SIZE))[None, :]
    net = Relay(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.08, fused=True)

    def encode(idx):
        return net(((x[idx] - mu) * scale).clamp(-5, 5), active[idx])

    for idx in draws.unbind(1):
        opt.zero_grad(set_to_none=True)
        k = encode(idx)
        opening = (k[..., :4] + net.bias2).masked_fill(~active[idx][..., None], -1e4)
        op = F.pad(opening.transpose(2, 3).reshape(n, SIZE, 2, 2, 50), (0, 1))
        main = -(F.log_softmax(op, -1) * y[idx]).sum((-1, -2))
        q = k[row, local, ix[idx]].reshape(-1, 1, 48)
        pred, d = net.next(
            q, k.reshape(-1, 50, 48), ix[idx].reshape(-1, 1), t[idx].reshape(-1, 1), active[idx].reshape(-1, 50)
        )
        reply = F.cross_entropy(pred.reshape(-1, 101), second[idx].flatten(), reduction="none").view(n, SIZE)
        down = d.view(n, SIZE, 3).gather(2, which[idx].unsqueeze(-1)).squeeze(-1)
        loss = (
            reply * first[idx] + F.binary_cross_entropy_with_logits(down, fallen[idx], reduction="none") * residual[idx]
        )
        if key != "detached":
            loss = loss + 0.7 * main[:, :, 0] + 0.35 * main[:, :, 1]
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
def forecast(net, x, live, p):
    # Score every first candidate. Keep an integrated second-pair matrix
    # and the conditional seven-state branch law for all 100 queries.
    n = len(x)
    i = tensor(np.arange(100) % 50)[None].expand(n, -1)
    t = tensor(np.arange(100) // 50)[None].expand(n, -1)
    logits, down = net.next(x.repeat(1, 2, 1), x, i, t, live)
    probs = logits.softmax(-1)
    q = probs[..., :100].view(n, 100, 50, 2)
    more = q.sum(-1)
    own, _, dies = net.grade[i].unbind(-1)
    stop = probs[..., 100]
    again = (more * own).sum(2)
    reverse = (more * (1 - own - dies)).sum(2)
    early, late = (q * dies[..., None]).sum(2).unbind(-1)
    mass = torch.stack([stop, again, reverse], -1)
    lost = mass * down.sigmoid()
    safe = mass - lost
    cond = torch.stack(
        [safe[:, :, 0], lost[:, :, 0], safe[:, :, 1], lost[:, :, 1], early, safe[:, :, 2], lost[:, :, 2] + late], 2
    )
    per = p.reshape(n, 100, 1)
    timed = (per * probs).sum(1)
    returns = (per * (q[..., 0] * dies)).sum(1)
    return cond.view(n, 2, 50, 7), timed, returns, probs


def train(z, split, key):
    start = time.monotonic()
    pack0 = pack(z, key, split)
    train, test = pack0[:2]
    use = test.any(0)
    labels = truth(z)
    weight = tensor(scheme(z["group"], train, test, key))
    data = (pack0, labels, weight)
    with np.load(old(split, "round")) as f:
        np.testing.assert_array_equal(f["r"], z["r"][use])
        p = tensor(f["q240"][:, 0])
    live = pack0[3][tensor(use)]
    actual = tensor(use)
    where = labels[0][actual] + 50 * labels[1][actual]
    outs = []
    for seed in SEEDS:
        net, x = one(data, key, seed)
        results = []
        for s in range(0, len(x), 512):
            a = slice(s, s + 512)
            cond, timed, returns, allprobs = forecast(net, x[a], live[a], p[a])
            diag = allprobs[torch.arange(len(cond), device=DEVICE), where[a]]
            results.append(tuple([cond, timed, returns, diag]))
        outs.append([torch.cat(vals) for vals in zip(*results, strict=True)])
    out = {
        k: torch.stack(vals).mean(0).cpu().numpy()
        for k, vals in zip(["cond", "timed", "returns", "given"], zip(*outs, strict=True), strict=True)
    }
    np.testing.assert_allclose(out["cond"].sum(3), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(out["timed"].sum(1), p.cpu().numpy().sum((1, 2)), atol=1.0e-6)
    np.testing.assert_allclose(out["returns"].sum(1), (out["cond"][..., 4] * p.cpu().numpy()).sum((1, 2)), atol=1.0e-6)
    assert not (out["timed"][:, :100].reshape(-1, 50, 2) * ~z["valid"][use, :, None]).any()
    np.savez(path(split, key), r=z["r"][use], **out)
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
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            train(z, split, key)
