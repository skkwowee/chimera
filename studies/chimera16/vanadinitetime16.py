"""Vanadinite. Does expected opening time affect a potential trade?
Predict the chance of the candidate pair opening by tick 32 given
it opens by tick 128. Mix two reply distributions at inference.
Early and late reply logits differ by a shared fixed adjustment.
Train on the observed interval only in training folds. Auxiliary
only and reversed timing are controls. No held timing enters the net.
"""

import time

import numpy as np
from pyromorphiteloss16 import FILE as REF
from vanadinitenet16 import (
    BATCH,
    ROOT,
    STEPS,
    F,
    build,
    development,
    g,
    prepare,
    targets,
    tensor,
    torch,
)
from vanadinitenet16 import Roster as Original

FILE = ROOT / "vanadinitetime-delay-local.npz"


class Roster(Original):
    def forward(self, x):
        n, t = x.shape[:2]
        live = x[..., 0].view(n, t, 5, 5) > 0
        valid = torch.stack([live, live.transpose(2, 3)], 2)
        v = F.silu(x.flatten(1, 2) @ self.enc) @ self.mix
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 20)
        r = torch.stack([raw[..., :10], raw[..., 10:].transpose(2, 3)], 2)
        first = F.pad((r[..., 0] - 4).masked_fill(~valid, -90).flatten(2), (1, 0))
        aux = r[..., 1:4].masked_fill(~valid[..., None], -90).logsumexp(4).flatten(2, 3) - 4
        ans = r[..., 7].transpose(3, 4).unsqueeze(3) + r[..., 8, None] - 3
        early = r[..., 1].flatten(2)
        ans = ans.masked_fill(self.eye[:, None, :] | ~valid.transpose(3, 4).unsqueeze(3), -90)
        reply = F.pad(ans.flatten(2, 4), (1, 0))
        if self.mode in ("timed", "reverse"):
            s = 0.6 if self.mode == "timed" else -0.6
            high = F.pad(ans.flatten(2, 4) + s, (1, 0))
            low = F.pad(ans.flatten(2, 4) - s, (1, 0))
            if self.training:
                reply = torch.cat([high, low], -1)
            else:
                a = early.sigmoid()[..., None]
                reply = (a * high.softmax(-1) + (1 - a) * low.softmax(-1)).clamp_min(1e-30).log()
        same = r[..., 5].transpose(3, 4).unsqueeze(3).expand_as(ans)
        other = r[..., 4].unsqueeze(4).expand_as(ans) + r[..., 6, None] * self.eye
        left = torch.cat([same[:, :, 0], other[:, :, 0]], -1)
        right = torch.cat([other[:, :, 1], same[:, :, 1]], -1)
        risk = aux[..., 2].unsqueeze(2) + torch.cat([left.flatten(2, 3), right.flatten(2, 3)], 2)
        return first, reply, risk, early, risk


def train(x, y, a, b, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Roster(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        f, q, h, aux, later = net(x[ix])
        target = a[ix]
        loss = -f.log_softmax(-1).gather(-1, target[..., None]).sum()
        idx = (target - 1).clamp_min(0)
        pred = q.gather(2, idx[..., None, None].expand(-1, -1, 1, q.shape[-1])).squeeze(2)
        if mode != "base":
            when = y[ix][..., 0, 0]
            hit = aux.gather(2, idx[..., None]).squeeze(-1)
            loss = loss + 0.3 * F.binary_cross_entropy_with_logits(
                hit, when, weight=(target > 0).float(), reduction="sum"
            )
            if mode != "aux":
                pred = torch.where(when[..., None] > 0, pred[..., :6], pred[..., 6:])
        reply = b[ix]
        slot = torch.where(reply > 0, 1 + (reply - 1) % 5, 0)
        err = -pred.log_softmax(-1).gather(-1, slot[..., None]).squeeze(-1)
        loss = loss + (err * (target > 0)).sum()
        logits = h.gather(2, idx[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
        mask = (target > 0)[..., None] & ~net.victim[idx]
        answer = reply > 0
        extra = later.gather(2, idx[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
        logits = torch.where(answer[..., None], extra, logits)
        mask = mask & ~(answer[..., None] & net.killer[idx])
        loss = loss + F.binary_cross_entropy_with_logits(logits, y[ix][..., 2], weight=mask.float(), reduction="sum")

        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for u, v in zip(avg, net.parameters(), strict=True):
                    u.add_(v)
    net.eval()
    with torch.no_grad():
        for u, v in zip(avg, net.parameters(), strict=True):
            v.copy_(u / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for j in ix.split(64, 1):
            out.append(net.summarize(x[j]))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def score(p, z):
    a, _, trade, helper, *_ = targets(z)
    idx = np.arange(len(a))
    label = np.where(a == 0, 0, 1 + (a - 1) * 6 + np.where(trade, helper % 5 + 1, 0))
    q = p[:, 36:].astype(float)
    np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
    triples = (q**2).sum(1) - 2 * q[idx, label] + 1
    traded = q[:, 1:].reshape(-1, 2, 5, 5, 6)[:, :, :, :, 1:]
    who = traded.sum((2, 3)).reshape(-1, 10)
    prob = who.sum(1)
    person = (who**2).sum(1) - 2 * trade * who[idx, helper] + trade + (prob - trade) ** 2
    return np.c_[p[:, :36], triples, person, (prob - trade) ** 2].astype("f")


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = build(inputs, z)("full")
    a, b, _, _, lead, _, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    label = np.zeros((*dead.shape, 3), "f")
    label[:, 0, 0] = lead <= 32
    label[:, :, 2] = dead
    y = tensor(label)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "timed", "aux", "reverse"):
            if split != "strict" and name not in ("base", "timed"):
                continue
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, name) for seed in (761, 762)], 0)
            if name == "base":
                with np.load(REF) as f:
                    np.testing.assert_allclose(p[:, :36], f[split + "_base"][:, :36], atol=2e-6)
            v = score(p, z)
            save[split + "_" + name] = v
            print(split, name, round(time.monotonic() - start, 2), v[:, 36:].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
