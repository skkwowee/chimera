"""Meranti. Combine timing, trade and trader survival with five-second balance.

Fixed before fitting. Primary is strict all-clock summed Brier over
seven outcomes. No death, or first death through tick 64 vs later,
crossed with which side loses more players or ties by tick 320.
Compare Tree to Parallel. Both estimate 20 victim and time classes
plus silence, killer identity, reply, survival and individual actions.
Tree learns the final outcome conditional on 13 paths through tick
192. Parallel learns it directly. Train-only transition frequencies
with half a count per legal cell anchor the logits. Predictions use
all possible paths. Cas drops trade and survival in the transition.
Winner fits the roster alone for T victory with no outcome offsets.
Other variants learn four offsets for the five-second balance.
All inputs are spectator estimates from the development games.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK, K, V
from irokonet16 import Response
from kauribank16 import FILE as KAURI
from kaurinet16 import features
from merantibank16 import FILE
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("tree", "parallel", "cas")
EXTRA = ("split_tree", "split_parallel")
TEST = EXTRA + ("winner", "wrong", "team", "silent", "old", "static", "swap", "reverse", "no_view", "rotate", "solo")
STEPS = 132
BATCH = 48


def path(s, key):
    return OUT / f"merantinet-{s}-{key}-local.npz"


def mapping(key):
    if key.endswith("parallel"):
        return np.zeros(13, int)
    if key == "cas":
        return np.repeat(np.arange(5), [1, 3, 3, 3, 3])
    return np.arange(13)


def rates(w, route, goal, key):
    kind = mapping(key)
    count = kind.max() + 1
    c = tensor(kind)[route]
    tab = w @ F.one_hot(c * 7 + goal, 7 * count).float()
    a = np.arange(count)[:, None]
    b = np.arange(7)
    ok = np.where(a == 0, (b == 0) | (b > 3), np.where(a <= count // 2, (b >= 1) & (b <= 3), b > 3))
    if count == 1:
        ok[:] = True
    mass = (tab.reshape(len(w), count, 7) + 0.5) * tensor(ok)
    return (mass / mass.sum(-1, keepdim=True)).log().clamp(min=-1.0e4)[:, None]


class Balance(Response):
    def __init__(self, n, key, prior):
        super().__init__(n, 40, 56, key)

        def weight(i, j, scale=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * scale / i**0.5)

        self.edge = weight(96, 24, 1.1)
        self.head = weight(32, 32, 0.32)
        self.price4 = weight(24, 1, 0.25)
        self.offset = nn.Parameter(torch.zeros(n, 1, 4, device=DEVICE))
        self.branch = tensor(mapping(key))
        self.anchor = prior
        self.length = prior.shape[2]
        self.out = weight(32, 8 * self.length, 0.23)
        self.reduce = tensor([0, 1, 2, 3, 1, 2, 3])
        self.index = tensor(np.arange(10)[:, None, None] % 5)

        if key in EXTRA:
            self.out = weight(64, 8 * self.length, 0.23)

    def forward(self, x, z, edge, live, opp):
        n, m = x.shape[:2]
        base = F.silu(z @ self.roster + self.c) @ self.price4
        price = base + 4 * self.offset
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.actor + self.b), 0.2, self.training) * live.reshape(n, m * 10, 1)
        h = a @ self.local
        if self.key != "solo":
            h = h + (a.view(n, m * 2, 5, 32).sum(2) @ self.team).repeat_interleave(5, 1)
        feat = (F.silu(h) @ self.head).view(n, m, 10, 32)
        player = feat[..., :8] + self.prior
        survival = feat[..., 8] - 2.7
        ar = feat[..., 15:21]
        rival = ar.reshape(n, m, 2, 5, 6).flip(2).repeat_interleave(5, 2)
        hidden = F.silu(edge.flatten(1, 2) @ self.edge + self.d)
        pair = (hidden @ self.end).view(n, m, 10, 5, 8)
        raw = pair[..., :2] + ar[..., :2].unsqueeze(3) + rival[..., 2:4] + self.delay
        rate = raw.masked_fill(~opp[..., None], -1.0e4)
        start = F.pad(rate.logsumexp(3).masked_fill(~live[..., None], -1.0e4).flatten(2), (0, 1))
        by = rate.transpose(3, 4).flatten(2, 3)
        reply = pair[..., 2:4] + rival[..., 4:6] + self.response
        stay = pair[..., 4:6] + 2.0
        resp = torch.cat([reply, stay], -1)
        # Pool both individual and directed pair information in the
        # same final readout for all variants.
        actor = (feat[..., 21:29] * live[..., None]).sum(2) * 0.35
        peak = hidden.view(n, m, 50, 24).masked_fill(~opp.flatten(2)[..., None], -1.0e4).amax(2)
        summary = torch.cat([actor, peak], -1)
        if self.key in EXTRA:
            # Post hoc stronger control. Retain separate pooled
            # messages and edge maxima for each victim side.
            sides = (feat[..., 21:29] * live[..., None]).view(n, m, 2, 5, 8).sum(3) * 0.35
            peaks = hidden.view(n, m, 2, 25, 24).masked_fill(~opp.reshape(n, m, 2, 25, 1), -1.0e4).amax(3)
            summary = torch.cat([sides, peaks], -1).flatten(2)
        shift = (summary @ self.out).view(n, m, self.length, 8)[..., :7]
        return price, start, by, player, survival, resp, shift + self.anchor

    def loss(self, out, live, opp, y, labels):
        price, start, by, actor, death, pair, finish = out
        first, route, won, author, trader, goal = y.unbind(2)

        def ce(p, t):
            return -p.log_softmax(-1).gather(-1, t[..., None]).squeeze(-1)

        loss = ce(start, first)
        link = by.gather(2, first.clamp(max=19)[..., None, None].expand(-1, -1, 1, 5)).squeeze(2)
        loss = loss + 0.8 * ce(link, author.clamp(min=0)) * (author >= 0)
        answer, safe = self.select(pair, opp, first, author)
        life = safe.gather(2, trader.clamp(max=4)[..., None]).squeeze(2)
        loss = (
            loss
            + ce(answer, trader) * (author >= 0)
            + F.softplus((1.0 - 2.0 * (route % 3 == 2)) * life) * (trader != 5)
        )
        score = finish.gather(2, self.branch[route][..., None, None].expand(-1, -1, 1, 7)).squeeze(2)
        loss = loss + ce(score, goal)
        mark = torch.zeros_like(goal) if self.key == "winner" else self.reduce[goal]
        pred = price.gather(2, mark[..., None]).squeeze(-1)
        loss = loss + F.softplus((1.0 - 2.0 * won) * pred)
        aux = F.binary_cross_entropy_with_logits(torch.cat([actor, death[..., None]], 3), labels, reduction="none").sum(
            -1
        )
        return (loss + 0.45 * (aux * live).sum(2) / live.sum(2)).mean(1).sum()

    def predict(self, out, live, opp):
        price, start, by, actor, death, pair, finish = out
        onset = start.softmax(-1)
        n, m = onset.shape[:2]
        links = (by.softmax(-1) * onset[..., :20, None]).view(n, m, 10, 2, 5).transpose(3, 4)
        rows = pair[:, :, self.killer]
        valid = opp[:, :, self.killer] & (self.constant != self.index)
        v = rows[..., :2].transpose(-1, -2).masked_fill(~valid[..., None, :], -1.0e4)
        resp = F.pad(v, (0, 1)).softmax(-1)[..., :5] * links[..., None]
        safe = (resp * rows[..., 2:4].transpose(-1, -2).sigmoid()).sum((3, 5))
        yes = resp.sum((3, 5))
        no = links.sum(3) - yes
        terminal = torch.stack([no, safe, yes - safe], -1).view(n, m, 2, 5, 2, 3).sum(3).transpose(2, 3)
        route = torch.cat([onset[..., 20:], terminal.flatten(2)], -1)
        result = (finish.softmax(-1)[:, :, self.branch] * route[..., None]).sum(2)
        if self.key == "winner":
            win = price[..., :1].sigmoid()
        else:
            win = (price.sigmoid()[:, :, self.reduce] * result).sum(2, keepdim=True)
        return torch.cat(
            [result, route, win, death.sigmoid() * live, actor[..., 0].sigmoid() * live, onset, price.sigmoid()], -1
        )


def fit(x, z, e, live, opp, y, aux, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * opp.flatten(1)).flatten(1))
    zm, zs = standard(z, w)
    model = Balance(len(tr), key, rates(w, y[:, 1], y[:, 5], key))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4),
            ((z[k] - zm) * zs).clamp(-4, 4),
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4),
            live[k],
            opp[k],
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), live[k], opp[k], y[k], aux[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = [model.predict(run(k), live[k], opp[k]) for k in idx.split(48, 1)]
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main(extra_only=False):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(KAURI) as f:
        g = dict(f)
    with np.load(FILE) as f:
        a = dict(f)
    for h in (g, a):
        np.testing.assert_array_equal(t["r"], h["r"])
    d = development()[0]
    valid = (t["live"][:, V] & t["live"][:, K]).reshape(-1, 10, 5)
    args = (
        tensor(np.pad(t["roster"], ((0, 0), (0, 56 - t["roster"].shape[1])))),
        tensor(t["live"]),
        tensor(valid),
        tensor(np.c_[t["start"], a["route"], t["won"], t["author"], t["reply"], a["path"]]),
        tensor(np.concatenate([t["targets"], (a["lag"] < 999)[..., None]], 2).astype("f")),
    )
    for s in ("strict",) if extra_only else SPLITS:
        split = folds(d, t["r"], s)
        for key in EXTRA if extra_only else MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, e = features(t, g, key)
            p = torch.stack([fit(x, args[0], e, *args[1:], split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for lo, hi in ((0, 7), (7, 20), (41, 62)):
                np.testing.assert_allclose(p[:, lo:hi].sum(1), 1, atol=2.0e-6)
            if not key.endswith("parallel"):
                np.testing.assert_allclose(p[:, 1:4].sum(1), p[:, 8:14].sum(1), atol=1.0e-6)
            assert not p[:, 21:31][~t["live"]].any()
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
