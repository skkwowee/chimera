"""Separately predict rapid and delayed second events with a learned
first-delay mixture. Test receives all bins and no observed delay."""

import numpy as np
from crocoitezirconnet16 import (
    ROOT,
    F,
    build,
    context,
    development,
    g,
    labels,
    relations,
    sample,
    targets,
    tensor,
    torch,
    update,
)

FILE = ROOT / "crocoitezircontime-gap-local.npz"


def train(x, b, tr, te, mode):
    torch.manual_seed(301)
    rng = np.random.default_rng(301)
    n = len(tr)

    def layer(i, j):
        return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") / i**0.5)

    params = [
        layer(x.shape[2] + 1, 20),
        layer(20, 14),
        layer(x.shape[2] + 1, 14),
        torch.nn.Parameter(torch.zeros(n, 4, 8, device="cuda")),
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
    gap = b["nxt"] - b["lag"]
    bins = tensor(np.searchsorted([32, 80, 128], b["lag"]).astype(np.int64))
    late = tensor((gap > 96).astype(np.int64))

    def run(ix, weights, training):
        a, h, c, _ = weights
        z = ((data[ix].flatten(1, 2) - mu) / sd).clamp(-4, 4)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return (F.dropout(F.silu(z @ a), 0.3, training) @ h + z @ c).reshape(n, -1, 50, 14)

    for k, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        out = run(ix, params, True).flatten(0, 1)
        e = first[ix].flatten()
        row = torch.arange(len(e), device="cuda")
        clock = bins[ix].flatten()
        delta = params[3][row // 48, clock] * (mode != "untimed")
        score = (out[:, :, :8] + delta[:, None]).reshape(-1, 50, 2, 4)
        score = score.gather(3, kind[e][:, :, None, None].expand(-1, -1, 2, 1)).squeeze(3)
        allowed = legal[e] & valid[ix].flatten(0, 1)
        quiet = out[row, e, 8] + 3.7
        logits = torch.cat([score.masked_fill(~allowed[:, :, None], -100).flatten(1), quiet[:, None]], 1)
        label = (2 * second[ix] + late[ix]).clamp_max(100).flatten()
        loss = F.cross_entropy(logits, label, reduction="sum")
        timing = F.cross_entropy(out[row, e, 10:], clock, reduction="sum")
        aux = F.cross_entropy(out[:, :, 9].masked_fill(~valid[ix].flatten(0, 1), -100), e, reduction="sum")
        ((loss + 0.4 * aux + 0.6 * timing) / 48).backward()
        opt.step()
        if k >= 120:
            with torch.no_grad():
                for u, v in zip(avg, params, strict=True):
                    u.add_(v / 120)
    result = np.zeros((len(x), 50, 14), "f")
    with torch.no_grad():
        for lo in range(0, te.sum(1).max(), 64):
            idx = np.stack([np.resize(np.flatnonzero(h)[lo : lo + 64], 64) for h in te])
            pred = run(tensor(idx), avg, False).cpu().numpy()
            for h, v in zip(te, pred, strict=True):
                take = np.flatnonzero(h)[lo : lo + 64]
                result[take] = v[: len(take)]
    result[:, :, 8] += 3.7
    return result, avg[3].cpu().numpy() * (mode != "untimed")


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
    base = make("full")
    print(np.bincount(b["branch"]), len(s), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "untimed", "static", "silent"):
            if split != "strict" and mode in ("silent",):
                continue
            x = direct.copy()
            if mode == "static":
                x[:, :, base.shape[2] + 8 :] = 0
            if mode == "silent":
                x[:, :, 36:44] = 0
            extra = line if mode not in ("static", "mute") else line * 0
            feat = np.concatenate([x, board, extra], 2).astype("f")
            key = split + "_" + mode
            b[key], b[key + "_delta"] = train(feat, b, tr[:, s], te[:, s], mode)
            b[split + "_fold"] = te[:, s].argmax(0)
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
