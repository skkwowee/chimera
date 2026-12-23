"""Does angular separation from the first victim affect a return?
Apply candidate-specific features to training and test logits."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitezirconnet16 import (
    ROOT,
    F,
    build,
    context,
    development,
    edges,
    g,
    labels,
    relations,
    sample,
    targets,
    tensor,
    torch,
    update,
)

FILE = ROOT / "crocoitezirconturn-score-local.npz"


def geometry(z, s, i, e, mode):
    p, w = edges()
    x = z["x"][s, 8]
    delta = x[:, :, :3] - z["x"][s, 7, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1, 32 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    pos = x[:, :, :3].copy()
    if mode in ("ahead", "back"):
        pos += delta * (2 if mode == "ahead" else -2)
    d = pos[:, None] - pos[:, :, None]
    gap = np.linalg.norm(d, axis=3).clip(1)
    near = np.exp(-gap / 600)
    unit = d / gap[:, :, :, None]
    a, v = p[e], w[e]
    if mode == "wrong":
        alt = rotate(x[:, :, 5] > 0)
        a, v = alt[i, a], alt[i, v]
    # Killer looking toward first victim. Candidate second attacker or
    # victim may be off that line. Distances use actual or projected poses.
    r = i[:, None]

    def turn(slot):
        dot = (unit[i, a, v][:, None] * unit[r, a[:, None], slot]).sum(2)
        return np.exp(4 * (dot - 1))

    return np.stack(
        [
            near[r, a[:, None], p],
            near[r, a[:, None], w],
            near[r, v[:, None], p],
            near[r, v[:, None], w],
            turn(p),
            turn(w),
        ],
        2,
    ).astype("f") * (mode != "mute")


def train(x, b, tr, te, mode, z):
    torch.manual_seed(301)
    rng = np.random.default_rng(301)
    n = len(tr)

    def layer(i, j):
        return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") / i**0.5)

    params = [
        layer(x.shape[2] + 1, 20),
        layer(20, 6),
        layer(x.shape[2] + 1, 6),
        torch.nn.Parameter(torch.zeros(n, 6, 4, device="cuda")),
    ]
    opt = torch.optim.AdamW(params, lr=0.01, weight_decay=1.2, fused=True)
    avg = [torch.zeros_like(v) for v in params]
    observed = b["firstedge"] < 50
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h & observed), (240, 48)) for h in tr]))
    # Moments only from training boards and valid edges.
    weight = tr.astype(float) / (tr @ b["valid"].sum(1))[:, None]
    mu = weight @ (x * b["valid"][:, :, None]).sum(1)
    sd = np.sqrt((weight @ ((x * x) * b["valid"][:, :, None]).sum(1) - mu**2).clip(0.0025))
    mu, sd = [tensor(v.astype("f"))[:, None] for v in (mu, sd)]
    data = tensor(x)
    valid = tensor(b["valid"])
    legal, kind = map(tensor, relations())
    first = tensor(b["firstedge"].astype(np.int64))
    second = tensor(b["nextedge"].astype(np.int64))
    geo = tensor(geometry(z, b["s"], np.arange(len(x)), b["firstedge"].clip(max=49), mode))

    def run(ix, weights, training):
        a, h, c, _ = weights
        z = ((data[ix].flatten(1, 2) - mu) / sd).clamp(-4, 4)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return (F.dropout(F.silu(z @ a), 0.3, training) @ h + z @ c).reshape(n, -1, 50, 6)

    for k, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        out = run(ix, params, True).flatten(0, 1)
        e = first[ix].flatten()
        adjust = (geo[ix].flatten(1, 2) @ params[3]).reshape(-1, 50, 4)
        score = (out[:, :, :4] + adjust).gather(2, kind[e].unsqueeze(2)).squeeze(2)
        allowed = legal[e] & valid[ix].flatten(0, 1)
        quiet = out[torch.arange(len(e), device="cuda"), e, 4] + 3.2
        logits = torch.cat([score.masked_fill(~allowed, -100), quiet[:, None]], 1)
        loss = F.cross_entropy(logits, second[ix].flatten(), reduction="sum")
        aux = F.cross_entropy(out[:, :, 5].masked_fill(~valid[ix].flatten(0, 1), -100), e, reduction="sum")
        ((loss + 0.4 * aux * (mode != "single")) / 48).backward()
        opt.step()
        if k >= 120:
            with torch.no_grad():
                for u, v in zip(avg, params, strict=True):
                    u.add_(v / 120)
    result = np.zeros((len(x), 50, 5), "f")
    with torch.no_grad():
        for lo in range(0, te.sum(1).max(), 64):
            idx = np.stack([np.resize(np.flatnonzero(h)[lo : lo + 64], 64) for h in te])
            pred = run(tensor(idx), avg, False).cpu().numpy()
            for h, v in zip(te, pred, strict=True):
                take = np.flatnonzero(h)[lo : lo + 64]
                result[take] = v[: len(take), :, :5]
    result[:, :, 4] += 3.2
    return result, avg[3].cpu().numpy()


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = update(z, targets(z), 32)
    s = b["s"]
    b["nextedge"] = labels(z, b)
    direct, support = build(z, b, make)
    board = np.broadcast_to(context(z, b)[:, None, :], (*direct.shape[:2], 6))
    line = support("project")
    print(np.bincount(b["branch"]), len(s), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("mute", "current", "ahead", "back", "wrong"):
            if split != "strict" and mode in ("back", "wrong"):
                continue
            x = direct.copy()
            feat = np.concatenate([x, board, line], 2).astype("f")
            key = split + "_" + mode
            b[key], b[key + "_coef"] = train(feat, b, tr[:, s], te[:, s], mode, z)
            b[split + "_fold"] = te[:, s].argmax(0)
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
