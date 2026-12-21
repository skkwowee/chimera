"""Iroko · the first casualty, a possible trade and the round.

Development only. No initial injured actor is supplied. At regular
preplant pauses, marginalize over all 50 possible opposing kills
and two onset times, plus no death. Given each opening killer, victim
and time, predict which other teammate of the victim will kill the
killer or nobody. The victim cannot trade. For each possible response
predict survival to the end of the three-second window. Learn a common
T-win logit with seven offsets for no loss and the six combinations
of victim side with no trade, trade surviving, trade dying. Condition
only losses on actual intervening events. At inference sum over every
branch. First deaths without identified living opposing killers train
the victim and ending losses but skip author and reply supervision.

Primary, fixed before fitting, is strict all-clock trade Brier for
Sequence vs Parallel. Parallel predicts the same seven branches with
an independent team readout and identical win pricing. Direct trains
only the roster logit. Solo removes team messages. Flat ties the trade
model over both onset bins. All action inputs are from both sides of
the demo, unsuitable for player advice. Aggregate actor predictions are
separate auxiliary outputs. Public intervals condition on held fits.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("sequence", "parallel", "direct")
TEST = ("silent", "gun", "step", "wrong", "team", "old", "static", "reverse", "swap", "solo", "flat", "no_view")
STEPS = 164
BATCH = 48


def path(s, key):
    return OUT / f"irokonet-{s}-{key}-local.npz"


def features(t, key):
    n = len(t["r"])
    live = t["live"]
    idx = np.arange(n)[:, None], t["peer"]
    h = t["heard"].astype("f")
    if key == "wrong":
        h = h[idx]
    if key == "team":
        a = live.reshape(n, 2, 5, 1, 1)
        total = (a * h.reshape(n, 2, 5, 2, 4)).sum(2) / a.sum(2).clip(min=1)
        h = np.repeat(total, 5, axis=1)
    if key == "old":
        h = h[:, :, :, [0, 1, 0, 1]]
    if key in ("silent", "gun", "step"):
        h[:, :, {"silent": slice(None), "gun": 0, "step": 1}[key]] = 0
    move = t["move"]
    lines = t["forward"]
    if key == "reverse":
        lines = t["back"]
    if key == "swap":
        move = move[idx]
        lines = lines[idx]
    if key == "static":
        lines = lines * 0
        move = move * 0
    state = t["state"].copy()
    old = t["old"].copy()
    # The cue archive also includes two directed step estimates.
    # Remove them here to isolate our listener test across variants.
    old = old[..., :8]
    if key == "no_view":
        state[..., 9:13] = 0
        old[..., 4:6] = 0
    edge = np.concatenate([state, lines, old, t["site"], t["weapon"][..., [0, 2, 4, 5, 16, 18, 20, 21]]], -1)
    edge = np.pad(edge, ((0, 0), (0, 0), (0, 0), (0, 1)))
    x = np.concatenate([t["kit"], move, t["action"], h.reshape(n, 10, 8)], -1)
    z = t["roster"]
    z = np.pad(z, ((0, 0), (0, -z.shape[-1] % 8)))
    assert edge.shape[-1] == 64
    return tensor(x.astype("f")), tensor(z), tensor(edge)


class Response(nn.Module):
    def __init__(self, n, w, z, key):
        super().__init__()

        def weight(i, j, s=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * s / (i**0.5))

        def bias(k):
            return nn.Parameter(torch.zeros(n, 1, k, device=DEVICE))

        self.roster = weight(z, 24)
        self.c = bias(24)
        self.price = weight(24, 1, 0.25)
        self.diff = bias(7)
        self.actor = weight(w, 32)
        self.b = bias(32)
        self.team = weight(32, 32, 0.3)
        self.local = weight(32, 32)
        self.head = weight(32, 24, 0.32)
        self.edge = weight(64, 24, 1.1)
        self.d = bias(24)
        self.end = weight(24, 8, 0.3)
        self.key = key
        self.prior = tensor([-2.0, -2.3, -2.3, -3.0, -3.0, -2.5, -3.0, -4.8])
        self.delay = tensor([-5.1, -4.4])
        self.finish = tensor([0.0, -2.3, -4.2, -6.0, -2.5, -4.4, -6.0])
        self.response = tensor([-3.1, -3.8])
        self.constant = tensor(np.arange(5))
        self.killer = tensor(np.repeat([5, 0], 5)[:, None] + np.arange(5))
        self.direct = key == "direct"
        self.parallel = key == "parallel"

    def forward(self, x, z, live, edge, opp):
        n, m = z.shape[:2]
        base = F.silu(z @ self.roster + self.c) @ self.price
        if self.direct:
            return base
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.actor + self.b), 0.22, self.training) * live.reshape(n, m * 10, 1)
        f = a @ self.local
        if self.key != "solo":
            g = a.view(n, m, 2, 5, 32).sum(3).reshape(n, m * 2, 32) @ self.team
            f = f + g.repeat_interleave(5, 1)
        feat = (F.silu(f) @ self.head).view(n, m, 10, 24)
        player = feat[..., :8] + self.prior
        side = (feat[..., 8:15] * live[..., None]).sum(2) * 0.38 + self.finish
        ar = feat[..., 15:21]
        rival = ar.reshape(n, m, 2, 5, 6).flip(2).repeat_interleave(5, 2)
        h = (F.silu(edge.flatten(1, 3) @ self.edge + self.d) @ self.end).view(n, m, 10, 5, 8)
        # Victim v, opponent k, time t. Mask all absent killers.
        rate = h[..., :2] + ar[..., :2].unsqueeze(3) + rival[..., 2:4] + self.delay
        rate = rate.masked_fill(~opp[..., None], -1e4)
        start = F.pad(rate.logsumexp(3).masked_fill(~live[..., None], -1e4).flatten(2), (0, 1))
        by = rate.transpose(3, 4).flatten(2, 3)
        reply = h[..., 2:4] + rival[..., 4:6] + self.response
        stay = h[..., 4:6] + 2.0
        if self.key == "flat":
            reply = reply.mean(-1, keepdim=True).expand_as(reply)
            stay = stay.mean(-1, keepdim=True).expand_as(stay)
        pair = torch.cat([reply, stay], -1)
        return base + self.diff * 4, start, by, player, side, pair

    def select(self, pair, opp, start, author):
        # Query candidate k as victim of the possible return kill.
        victim = start.clamp(max=19) // 2
        k = (1 - victim // 5) * 5 + author.clamp(min=0)
        potential = pair.gather(2, k[..., None, None, None].expand(-1, -1, 1, 5, 4)).squeeze(2)
        present = opp.gather(2, k[..., None, None].expand(-1, -1, 1, 5)).squeeze(2)
        allow = present & (self.constant != victim[..., None] % 5)
        step = (start % 2)[..., None, None].expand(-1, -1, 5, 1)
        reply = potential.gather(3, step).squeeze(3).masked_fill(~allow, -1e4)
        safe = potential.gather(3, step + 2).squeeze(3)
        return F.pad(reply, (0, 1)), safe

    def infer(self, out, live, opp):
        win, start, by, player, side, pair = out
        onset = start.softmax(-1)
        links = by.softmax(-1) * onset[..., :20, None]
        n, m = links.shape[:2]
        joint = links.view(n, m, 10, 2, 5).transpose(3, 4)
        if self.parallel:
            terminal = side.softmax(-1)
            credit = torch.zeros_like(live, dtype=torch.float)
        else:
            rows = pair[:, :, self.killer]
            valid = opp[:, :, self.killer] & (self.constant != torch.arange(10, device=DEVICE)[:, None, None] % 5)
            v = rows[..., :2].transpose(-1, -2).masked_fill(~valid[..., None, :], -1e4)
            resp = F.pad(v, (0, 1)).softmax(-1)[..., :5] * joint[..., None]
            safe = (resp * rows[..., 2:4].transpose(-1, -2).sigmoid()).sum((3, 4, 5))
            credit = resp.sum((3, 4)).reshape(n, m, 2, 5, 5).sum(3).flatten(2)
            yes = resp.sum((3, 4, 5))
            no = joint.sum((3, 4)) - yes
            outcome = torch.stack([no, safe, yes - safe], -1).view(n, m, 2, 5, 3).sum(3).flatten(2)
            terminal = torch.cat([onset[..., 20:], outcome], 2)
        prob = (win.sigmoid() * terminal).sum(-1, keepdim=True)
        return torch.cat(
            [prob, onset, terminal, (player.sigmoid() * live[..., None]).flatten(2), links.flatten(2), credit], 2
        )


def fit(x, z, edge, opp, y, live, labels, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    w = tensor(tr.astype("f"))
    zm, zs = standard(z, w)
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(edge.flatten(0, 2), (w[..., None, None] * live[:, :, None] * opp).flatten(1))
    model = Response(n, x.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    index = tensor(np.stack([rng.choice(np.flatnonzero(b), (STEPS, BATCH)) for b in tr]))

    def run(k):
        norm = ((z[k] - zm) * zs).clamp(-4, 4)
        if model.direct:
            return model(None, norm, None, None, None)
        pair = ((edge[k] - em[:, :, None, None]) * es[:, :, None, None]).clamp(-4, 4)
        return model(((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4), norm, live[k], pair, opp[k])

    def ce(raw, target):
        return -F.log_softmax(raw, -1).gather(-1, target[..., None]).squeeze(-1)

    for k in index.unbind(1):
        opt.zero_grad(set_to_none=True)
        out = run(k)
        start, end, won, author, trader = y[k].unbind(-1)
        if model.direct:
            logit = out
            loss = 0
        else:
            base, p, by, actor, side, pair = out
            logit = base.gather(2, end[..., None])
            per = F.binary_cross_entropy_with_logits(actor, labels[k], reduction="none")
            per = (per * live[k][..., None]).sum((2, 3)) / live[k].sum(-1)
            link = by.gather(2, start.clamp(max=19)[..., None, None].expand(-1, -1, 1, 5)).squeeze(2)
            loss = ce(p, start) + 0.45 * per + 0.8 * ce(link, author.clamp(min=0)) * (author >= 0)
            if model.parallel:
                loss = loss + ce(side, end)
            else:
                answer, safe = model.select(pair, opp[k], start, author)
                cost = ce(answer, trader) * (author >= 0)
                s = safe.gather(2, trader.clamp(max=4)[..., None]).squeeze(2)
                stable = ((end == 2) | (end == 5)).float()
                life = F.binary_cross_entropy_with_logits(s, stable, reduction="none")
                loss = loss + cost + life * (trader != 5)
        loss = loss + F.binary_cross_entropy_with_logits(logit.squeeze(-1), won.float(), reduction="none")
        loss.mean(1).sum().backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        valid = tensor(np.stack([np.resize(np.flatnonzero(t), m) for t in te]))
        keep = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = []
        for k in valid.split(96, 1):
            out = run(k)
            result.append(out.sigmoid() if model.direct else model.infer(out, live[k], opp[k]))
        return torch.cat(result, 1)[keep][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    y = tensor(np.c_[t["start"], t["end"], t["won"], t["author"], t["reply"]].astype(np.int64))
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
            assert np.isfinite(p).all() and p.min() > -1e-6 and p.max() <= 1.000001
            if p.shape[1] > 1:
                np.testing.assert_allclose(p[:, 1:22].sum(1), 1, atol=1e-6)
                np.testing.assert_allclose(p[:, 22:29].sum(1), 1, atol=1e-6)
                assert not p[:, 1:21].reshape(-1, 10, 2)[~t["live"]].any()
                np.testing.assert_allclose(p[:, 109:209].reshape(-1, 20, 5).sum(2), p[:, 1:21], atol=1e-6)
                if key != "parallel":
                    np.testing.assert_allclose(p[:, 209:].sum(1), p[:, [24, 25, 27, 28]].sum(1), atol=1e-6)
                    assert not p[:, 209:][~t["live"]].any()
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
