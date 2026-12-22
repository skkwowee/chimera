"""Pyromorphite. Does named trader supervision help?
Keep the same roster factorization. Pool reply probability across
traders, pool the opening over killers, or alter the loss weights.
Always train the subsequent survival branches using the actual opening
and reply flag. Never condition on a held outcome.
"""

import time

import numpy as np
from pyromorphitenet16 import (
    BATCH,
    REF,
    ROOT,
    STEPS,
    F,
    Roster,
    build,
    designs,
    development,
    g,
    prepare,
    targets,
    tensor,
    torch,
)

FILE = ROOT / "pyromorphiteloss-credit-local.npz"


def train(x, y, a, b, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Roster(len(tr), x.shape[-1], "split")
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        f, q, h, aux, later = net(x[ix])
        target = a[ix]
        if mode == "victim":
            v = torch.cat([f[..., :1], f[..., 1:].reshape(*f.shape[:2], 10, 5).logsumexp(-1)], -1)
            t = torch.where(target > 0, 1 + (target - 1) // 5, 0)
            loss = -v.log_softmax(-1).gather(-1, t[..., None]).sum()
        else:
            loss = -f.log_softmax(-1).gather(-1, target[..., None]).sum()
        idx = (target - 1).clamp_min(0)
        pred = q.gather(2, idx[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        reply = b[ix]
        slot = torch.where(reply > 0, 1 + (reply - 1) % 5, 0)
        err = -pred.log_softmax(-1).gather(-1, slot[..., None]).squeeze(-1)
        if mode == "pooled":
            pooled = torch.stack([pred[..., 0], pred[..., 1:].logsumexp(-1)], -1)
            err = -pooled.log_softmax(-1).gather(-1, (reply > 0).long()[..., None]).squeeze(-1)
        loss = loss + ({"less": 0.25, "more": 2.0}.get(mode, 1.0)) * (err * (target > 0)).sum()
        logits = h.gather(2, idx[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
        mask = (target > 0)[..., None] & ~net.victim[idx]
        answer = reply > 0
        extra = later.gather(2, idx[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
        logits = torch.where(answer[..., None], extra, logits)
        mask = mask & ~(answer[..., None] & net.killer[idx])
        loss = loss + ({"survive": 2.0, "opening": 0.25}.get(mode, 1.0)) * F.binary_cross_entropy_with_logits(
            logits, y[ix][..., 2], weight=mask.float(), reduction="sum"
        )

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


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = build(inputs, z)("full")
    a, b, *_, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    y = tensor(np.concatenate([designs(z)["base"], dead[:, :, None]], 2).astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "pooled", "victim", "less", "more", "survive", "opening"):
            if split != "strict" and name not in ("base", "pooled", "victim", "less"):
                continue
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, name) for seed in (761, 762)], 0)
            np.testing.assert_allclose(p[:, :36].sum(1), 1, atol=2e-6)
            if name == "base":
                with np.load(REF) as f:
                    np.testing.assert_allclose(p[:, :36], f[split + "_noneold"], atol=2e-6)
            save[split + "_" + name] = np.c_[p[:, :36], p[:, 100:]]
            print(split, name, round(time.monotonic() - start, 2), p[:, -1].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
