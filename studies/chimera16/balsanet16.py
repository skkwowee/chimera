"""Balsa · who gets the next kill after an injury?

Spectator-only development. Model every living pair eight ticks after
the index injury. The prespecified comparison within this cycle is
winner Brier for Edge vs Roster at the earliest eligible 5v5 pause
per round. Secondary tests compare all updates, equal rosters and the
timed victim distribution. No held performance sets training length.

Edge combines Teak's actor risk with scores for each living opposing
shooter at two horizons. Sum those intensities for a competing risk
over 20 slot/timing outcomes plus no casualty. The author loss is
conditional on a known opposing killer at the next death, even if the
kill was by utility. No-author keeps the pair scores without that
auxiliary supervision. The death head includes deaths of any cause.
A conditional shooter distribution is a ranking among live opponents.

Integrate win over the casualty balance given victim and time. Actor
omits pair scores. Parallel keeps paired onset and estimates the final
balance directly with the same conditional win prices. Raw uses direct
balance and a direct win correction. Roster omits all learned actor
shifts. The Only model learns this direct shift without tactics.

All use the latest pose and the latest movement increment in Teak's
five history slots unless Full. Old repeats earlier movement, Swap
substitutes a teammate's, Still deletes motion, Fixed masks past pair
features. Rotate cycles past pair changes among living attacking
teammates. No_view drops estimated vision, including pair observations.
Sound controls operate on the two latest bins. A teammate substitute
uses self when alone. Feature availability is identical between train
and test. Observed future events only select losses during training.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from balsabank16 import BANK
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from sumacnet16 import standard
from teaknet16 import Net
from teaknet16 import features as actor
from torch import nn
from torch.nn import functional as F

MAIN = ("edge", "roster", "actor", "parallel")
TEST = (
    "raw",
    "only",
    "no_author",
    "full",
    "fixed",
    "rotate",
    "old",
    "swap",
    "still",
    "no_view",
    "silent",
    "team",
    "wrong",
    "flat",
)
STEPS = 160
BATCH = 48


def path(s, key):
    return OUT / f"balsanet-{s}-{key}-local.npz"


def features(t, key):
    keep = {**t}
    n = len(t["e"])
    if key != "full":
        for name in ("motion", "sight", "hidden", "stat"):
            count = 4 if name == "motion" else 5
            seq = t[name].reshape(n, 10, count, -1)
            idx = -2 if name == "motion" and key == "old" else -1
            keep[name] = np.repeat(seq[:, :, [idx]], count, axis=2).reshape(n, 10, -1)
        a = t["sound"].reshape(n, 10, 2, 5)
        keep["sound"] = a[:, :, :, [3, 4, 3, 4, 4]].reshape(n, 10, 10)
    x, z = actor(keep, {"swap": "motion", "still": "static"}.get(key, key))
    edge = t["edge"].copy()
    if key == "fixed":
        edge[..., 16:] = 0
    if key == "rotate":
        idx = t["peer"].reshape(n, 2, 5)[:, ::-1] % 5
        alt = np.repeat(idx, 5, 1)
        edge[..., 16:] = np.take_along_axis(edge[..., 16:], alt[..., None], axis=2)
    if key == "no_view":
        edge[..., [3, 4, 20, 21, 23]] = 0
    return x, z, tensor(edge)


class Pair(Net):
    def __init__(self, n, w, r, key):
        super().__init__(n, w, r, "direct" if key == "only" else key)
        self.separate = key in ("raw", "parallel")
        self.pair = key not in ("roster", "only", "actor")
        self.left = nn.Parameter(torch.randn(n, 24, 24, device=DEVICE) * 0.22)
        self.right = nn.Parameter(torch.randn(n, 24, 2, device=DEVICE) * 0.08)
        self.bias = nn.Parameter(torch.zeros(n, 1, 24, device=DEVICE))
        self.initial = tensor([0.0, -0.3, -1.2, -0.3])

    def forward(self, x, z, live, edge, opp):
        n, m = z.shape[:2]
        base = F.silu(z @ self.z + self.b) @ self.win - 0.35
        if self.key == "roster":
            return base
        a = F.silu(x.flatten(1, 2) @ self.encoder + self.c)
        a = F.dropout(a, 0.25, self.training) * live.reshape(n, m * 10, 1)
        pool = a.view(n, m, 2, 5, 48).sum(3).view(n, m * 2, 48)
        msg = pool @ self.team + pool.view(n, m, 2, 48).flip(2).flatten(1, 2) @ self.other
        f = a @ self.self0 + msg.repeat_interleave(5, 1)
        v = (F.silu(f) @ self.out + self.d).view(n, m, 10, 32)
        if self.raw or self.direct:
            base = base + 0.18 * (v[..., 0] * live).sum(-1, keepdim=True)
            if self.direct:
                return base
        start = v[..., 1:3] + self.open
        if self.pair:
            link = F.silu(edge.flatten(1, 3) @ self.left + self.bias) @ self.right
            source = v[..., 25:27].reshape(n, m, 2, 5, 2).flip(2).repeat_interleave(5, 2)
            link = (link.view(n, m, 10, 5, 2) + source).masked_fill(~opp[..., None], -1e4)
            start = start + link.logsumexp(3) - opp.sum(3, keepdim=True).float().log()
        else:
            link = torch.zeros_like(edge[..., :2]).masked_fill(~opp[..., None], -1e4)
        by = link.transpose(3, 4).flatten(2, 3)
        opening = F.pad(start.masked_fill(~live[..., None], -1e4).flatten(2), (0, 1))
        player = v[..., 3:15] + self.prior
        if not self.raw:
            base = base + self.offset * 4
        if self.separate:
            phase = (v[..., 15:19] * live[..., None]).sum(2) * 0.35 + self.initial
            return base, opening, phase, player, by
        branch = v[..., 19:25].unflatten(-1, (2, 3)).index_select(3, self.bytime) + self.mask[:, None, :]
        return base, opening, branch.flatten(2, 3), player, by


def fit(x, z, edge, opp, y, live, labels, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    w = tensor(tr.astype("f"))
    zm, zs = standard(z, w)
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(edge.flatten(0, 2), (w[..., None, None] * live[:, :, None] * opp).flatten(1))
    model = Pair(n, x.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    index = tensor(np.stack([rng.choice(np.flatnonzero(b), (STEPS, BATCH)) for b in tr]))
    aux = tensor(np.array([[1.0] * 12] * 5 + [[1.0] * 6 + [0.0] * 6] * 5, "f"))

    def run(k):
        pair = ((edge[k] - em[:, :, None, None]) * es[:, :, None, None]).clamp(-4, 4) if model.pair else edge[k]
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4),
            ((z[k] - zm) * zs).clamp(-4, 4),
            live[k],
            pair,
            opp[k],
        )

    def ce(raw, target):
        return -F.log_softmax(raw, -1).gather(-1, target[..., None]).squeeze(-1)

    for k in index.unbind(1):
        opt.zero_grad(set_to_none=True)
        out = run(k)
        start, end, won, author = y[k].unbind(-1)
        if model.direct:
            logit = out
            loss = 0
        else:
            base, p, q, actor, by = out
            logit = base if model.raw else base.gather(2, end[..., None])
            if model.separate:
                phase = ce(q, end)
            else:
                cond = q.gather(2, start.clamp(max=19)[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
                phase = ce(cond, (end - 1).clamp(min=0)) * (start < 20)
            scale = live[k][..., None] * aux
            per = F.binary_cross_entropy_with_logits(actor, labels[k], reduction="none")
            loss = ce(p, start) + phase + 4 * (per * scale).sum((2, 3)) / scale.sum((2, 3))
            if model.pair and key != "no_author":
                link = by.gather(2, start.clamp(max=19)[..., None, None].expand(-1, -1, 1, 5)).squeeze(2)
                loss = loss + 0.65 * ce(link, author.clamp(min=0)) * (author >= 0)
        loss = loss + F.binary_cross_entropy_with_logits(logit.squeeze(-1), won.float(), reduction="none")
        loss.mean(1).sum().backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        valid = tensor(np.stack([np.resize(np.flatnonzero(t), m) for t in te]))
        keep = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = []
        for k in valid.split(128, 1):
            out = run(k)
            if model.direct:
                result.append(out.sigmoid())
                continue
            base, p, q, actor, by = out
            p = p.softmax(-1)
            if model.separate:
                end = q.softmax(-1)
            else:
                end = torch.cat([p[..., 20:], (q.softmax(-1) * p[..., :20, None]).sum(2)], 2)
            win = base.sigmoid() if model.raw else (end * base.sigmoid()).sum(-1, keepdim=True)
            joint = by.softmax(-1) * p[..., :20, None]
            result.append(
                torch.cat([win, p, end, (actor.sigmoid() * live[k][..., None]).flatten(2), joint.flatten(2)], 2)
            )
        return torch.cat(result, 1)[keep][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    y = tensor(np.c_[t["start"], t["outcome"], t["won"], t["author"]].astype(np.int64))
    labels = tensor(t["targets"])
    live = tensor(t["live"])
    opp = tensor(np.repeat(t["live"].reshape(-1, 2, 5)[:, ::-1], 5, 1))
    for s in SPLITS:
        pair = folds(d, t["r"], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, z, edge = features(t, key)
            p = (
                torch.stack([fit(x, z, edge, opp, y, live, labels, pair, key, seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            if p.shape[1] > 1:
                np.testing.assert_allclose(p[:, 1:22].sum(1), 1, atol=1e-6)
                np.testing.assert_allclose(p[:, 22:26].sum(1), 1, atol=1e-6)
                assert not p[:, 1:21].reshape(-1, 10, 2)[~t["live"]].any()
                np.testing.assert_allclose(p[:, 146:].reshape(-1, 20, 5).sum(2), p[:, 1:21], atol=1e-6)
            np.savez(path(s, key), e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
