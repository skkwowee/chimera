"""Mimetite. Why did rotated injury labels help the casualty task?
Compare reduced auxiliary weight, no auxiliary supervision, and
side averages with and without the named player's own label.
The same Adamite inputs, roster head and resampling apply throughout.
"""

import time

import numpy as np
from erythritenet16 import BATCH, STEPS, F, Roster
from mimetitenet16 import FILE as REF
from mimetitenet16 import ROOT, build, designs, development, g, prepare, targets, tensor, torch

FILE = ROOT / "mimetiteweight-gradient-local.npz"


def team(x, live, exclude):
    q = x.reshape(-1, 2, 5, 2).astype("f")
    v = live.reshape(-1, 2, 5, 1)
    count = v.sum(2, keepdims=True)
    value = q.sum(2, keepdims=True)
    if exclude:
        value = np.where(count > 1, value - q, q)
        count = (count - 1).clip(min=1)
    return ((value / count.clip(min=1)) * v).reshape(x.shape)


def train(x, y, a, b, tr, te, seed, weight):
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
        loss = loss + weight * F.binary_cross_entropy_with_logits(aux, y[ix][..., :2], reduction="sum")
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
    labels = designs(z)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        arms = dict(
            none=(labels["base"], 0.0),
            light=(labels["base"], 0.08),
            wrong=(labels["wrong"], 0.4),
            team=(team(labels["both"], z["live"], False), 0.4),
            peer=(team(labels["both"], z["live"], True), 0.4),
            heavy=(labels["base"], 1.0),
            soft=(team(labels["base"], z["live"], False), 0.4),
        )
        for name, (aux, weight) in arms.items():
            if split != "strict" and name not in ("none", "light", "wrong", "team"):
                continue
            y = tensor(np.concatenate([aux, dead[:, :, None]], 2).astype("f"))
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, weight) for seed in (761, 762)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            if name == "wrong" and split == "strict":
                with np.load(REF) as f:
                    np.testing.assert_allclose(p, f["strict_wrong"], atol=2e-6)
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
        with np.load(REF) as f:
            for key in ("r", "t", "u"):
                np.testing.assert_array_equal(z[key], f[key])
            for name in ("base", "both"):
                save[split + "_" + name] = f[split + "_" + name]
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
