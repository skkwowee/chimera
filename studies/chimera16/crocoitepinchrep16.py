"""Normalize directed hazards jointly with no-death and tie logits.
Only observed training edges supervise their conditional reply heads."""

import numpy as np
from crocoiteforknet16 import ROOT, F, development, g, sample, tensor, torch
from crocoitepinchedges16 import build, targets

FILE = ROOT / "crocoitepinchrep-duels-local.npz"


def context(z, a):
    s = a["s"]
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    hp = x[:, :, 5] * live / 100
    gear = x[:, :, 7] * live / 4500
    return np.c_[
        (z["t"][s] - z["start"][s]) / 6400,
        live[:, :5].sum(1),
        live[:, 5:].sum(1),
        hp[:, :5].sum(1) - hp[:, 5:].sum(1),
        gear[:, :5].sum(1) - gear[:, 5:].sum(1),
        a["feed"] < 5,
    ].astype("f")


def fit(x, board, a, tr, te, seed, mode, shuffle):
    torch.manual_seed(seed)
    n = len(tr)

    def layer(i, j):
        return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") / i**0.5)

    params = [
        layer(x.shape[2] + 1, 24),
        layer(board.shape[1] + 1, 24),
        layer(24, 8),
        layer(board.shape[1] + 1, 2),
        layer(24, 24),
        layer(24, 24),
        layer(24, 24),
        layer(24, 2),
    ]
    avg = [torch.zeros_like(v) for v in params]
    opt = torch.optim.AdamW(params, lr=0.012, weight_decay=0.55, fused=True)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(t), (320, 64)) for t in tr]))
    mu = tensor(np.stack([x[t][a["valid"][t]].mean(0) for t in tr])[:, None])
    sd = tensor(np.stack([x[t][a["valid"][t]].std(0) for t in tr])[:, None]).clamp_min(0.05)
    y = tensor(a["firstedge"].astype(np.int64))
    follow = tensor(a["branch"].astype(np.int64))
    delay = tensor((a["lag"] <= 32).astype("f"))
    shuffle = tensor(shuffle.astype("f"))
    mask = tensor(a["valid"].astype("f"))
    x = tensor(x)
    board = tensor(np.c_[board, np.ones(len(board))].astype("f"))

    def run(ix, pars, train):
        w, b, v, h, global_, attacker, victim, quiet = pars
        raw = ((x[ix].flatten(1, 2) - mu) / sd).clamp(-5, 5)
        raw = torch.cat([raw, torch.ones_like(raw[:, :, :1])], 2)
        hidden = (raw @ w).reshape(n, -1, 50, 24) + (board[ix] @ b)[:, :, None]
        local = F.silu(hidden) * mask[ix][:, :, :, None]
        matrix = local.reshape(n, -1, 2, 5, 5, 24)
        total = local.sum(2) / 15
        # Each ordered pair sees the other candidates who could eliminate
        # that attacker, and the allies competing to eliminate this victim.
        incoming = matrix.sum(3).flip(2)
        shared = matrix.sum(3)
        if mode == "wrong":
            incoming = shuffle[ix] @ incoming
        if mode != "global":
            left = (incoming.reshape(n, -1, 24) @ attacker).reshape(n, -1, 2, 5, 1, 24)
            right = (shared.reshape(n, -1, 24) @ victim).reshape(n, -1, 2, 1, 5, 24)
            hidden = hidden + (left + right).reshape(n, -1, 50, 24) / 4
        hidden = hidden + (total @ global_)[:, :, None]
        out = (F.dropout(F.silu(hidden), 0.2, train).flatten(1, 2) @ v).reshape(n, -1, 50, 8)
        logits = torch.cat([out[:, :, :, 0] - 1000 * (1 - mask[ix]), board[ix] @ h + 4 + total @ quiet], 2)
        return logits, out

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits, out = run(ix, params, True)
        truth = y[ix].flatten()
        index = truth.clamp_max(49)
        picked = out.reshape(-1, 50, 8)[torch.arange(len(index), device="cuda"), index]
        loss = F.cross_entropy(logits.flatten(0, 1), truth, reduction="sum")
        term = F.cross_entropy(picked[:, 2:], follow[ix].flatten(), reduction="none")
        term += 0.5 * F.binary_cross_entropy_with_logits(picked[:, 1], delay[ix].flatten(), reduction="none")
        ((loss + (term * (truth < 50)).sum()) / 64).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for v, p in zip(avg, params, strict=True):
                    v.add_(p / 160)
    with torch.no_grad():
        pred = np.zeros((len(x), 352), "f")
        for lo in range(0, te.sum(1).max(), 96):
            ix = tensor(np.stack([np.resize(np.flatnonzero(t), lo + 96)[lo:] for t in te]))
            logits, out = run(ix, avg, False)
            p = logits.softmax(2)
            mass = p[:, :, :50]
            joint = mass[:, :, :, None] * out[:, :, :, 2:].softmax(3)
            value = torch.cat([p[:, :, 50:], mass * out[:, :, :, 1].sigmoid(), joint.flatten(2, 3)], 2)
            for t, v in zip(te, value.cpu().numpy(), strict=True):
                j = np.flatnonzero(t)[lo : lo + 96]
                pred[j] = v[: len(j)]
    np.testing.assert_allclose(pred[:, :2].sum(1) + pred[:, 52:].sum(1), 1, atol=1e-5)
    return pred


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = targets(z)
    make = build(z, a)
    board = context(z, a)
    s = a["s"]
    print(len(s), np.bincount(a["branch"]), flush=True)
    from crocoitecostnet16 import rotate

    live = z["x"][s, 4, :, 5] > 0
    shuffle = np.eye(5)[rotate(live).reshape(-1, 2, 5) % 5]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("global", "local", "wrong"):
            a[split + "_" + mode] = fit(make("full"), board, a, tr[:, s], te[:, s], 1103, mode, shuffle)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
