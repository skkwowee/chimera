"""Vanadinite. Does separation between the first victim and replying
teammate matter? Append geometry only to reply logits. Use three
distances to recover the angle at the candidate killer, preserving
vertical separation. The rotated control moves helper positions to
a live teammate, keeping the shooter inputs fixed. Development only.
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
    designs,
    development,
    g,
    prepare,
    targets,
    tensor,
    torch,
)
from vanadinitenet16 import Roster as Original

FILE = ROOT / "vanadiniteangle-space-local.npz"

from adamitenet16 import RAYS, align, rotate


def geometry(z, mode):
    with np.load(RAYS) as f:
        ix = align(f, z)
        x = f["pose"][ix, :, :3]
        vel = f["stride"][ix]
    if mode in ("forward", "back"):
        x = x + (16 if mode == "forward" else -16) * vel
    peer = rotate(z["live"])
    other = x[np.arange(len(x))[:, None], peer] if mode == "wrong" else x

    def distance(a, b):
        return np.linalg.norm(a[:, :, None] - b[:, None], axis=-1).clip(1)

    a, b = x[:, :5], x[:, 5:]
    h, k = other[:, :5], other[:, 5:]
    return tensor(
        np.stack([distance(a, b), distance(a, h), distance(b, k), distance(b, h), distance(a, k)], -1)
        .reshape(-1, 25, 5)
        .astype("f")
    )


class Roster(Original):
    def forward(self, x):
        n, t = x.shape[:2]
        geo = x[..., -5:].reshape(n, t, 5, 5, 5)
        x = x[..., :-5]
        live = x[..., 0].view(n, t, 5, 5) > 0
        valid = torch.stack([live, live.transpose(2, 3)], 2)
        v = F.silu(x.flatten(1, 2) @ self.enc) @ self.mix
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 20)
        r = torch.stack([raw[..., :10], raw[..., 10:].transpose(2, 3)], 2)
        first = F.pad((r[..., 0] - 4).masked_fill(~valid, -90).flatten(2), (1, 0))
        aux = r[..., 1:4].masked_fill(~valid[..., None], -90).logsumexp(4).flatten(2, 3) - 4
        ans = r[..., 7].transpose(3, 4).unsqueeze(3) + r[..., 8, None] - 3
        if self.mode != "base":
            d = geo[..., 0]
            vk = torch.stack([d, d.transpose(2, 3)], 2)[..., None]
            vh = torch.stack([geo[..., 1], geo[..., 2]], 2).unsqueeze(4)
            kh = torch.stack([geo[..., 3], geo[..., 4]], 2).unsqueeze(3)
            cos = ((vk.square() + kh.square() - vh.square()) / (2 * vk * kh)).clamp(-1, 1)
            spread = torch.exp(-8 * (1 - cos))
            near = torch.exp(-vh / 480)
            if self.mode == "near":
                spread = 0
            if self.mode == "spread":
                near = 0
            ans = ans + near * r[..., 1].transpose(3, 4).unsqueeze(3) + spread * r[..., 2].transpose(3, 4).unsqueeze(3)
        ans = ans.masked_fill(self.eye[:, None, :] | ~valid.transpose(3, 4).unsqueeze(3), -90)
        reply = F.pad(ans.flatten(2, 4), (1, 0))
        same = r[..., 5].transpose(3, 4).unsqueeze(3).expand_as(ans)
        other = r[..., 4].unsqueeze(4).expand_as(ans) + r[..., 6, None] * self.eye
        left = torch.cat([same[:, :, 0], other[:, :, 0]], -1)
        right = torch.cat([other[:, :, 1], same[:, :, 1]], -1)
        risk = aux[..., 2].unsqueeze(2) + torch.cat([left.flatten(2, 3), right.flatten(2, 3)], 2)
        return first, reply, risk, aux[..., :2], risk


def train(x, y, a, b, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Roster(len(tr), x.shape[-1] - 5, mode)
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
        pred = q.gather(2, idx[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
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
    base = build(inputs, z)("full")
    a, b, *_, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    y = tensor(np.concatenate([designs(z)["base"], dead[:, :, None]], 2).astype("f"))
    spatial = {k: geometry(z, k) for k in ("space", "wrong", "forward", "back")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "space", "near", "spread", "wrong", "forward", "back"):
            if split != "strict" and name not in ("base", "space", "wrong"):
                continue
            x = torch.cat([base, spatial.get(name, spatial["space"])], 2)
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
