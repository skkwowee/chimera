"""Compare binary, two-stage, and competing clock losses with a shared encoder.
Winner conditional loss includes only observed strictly ordered damage."""

import numpy as np
from crocoitepreaimcombat16 import ROOT, build, development, g, sample, torch
from crocoiterescuenet16 import F, tensor

FILE = ROOT / "crocoitepreaimstage-risk-local.npz"


def fit(x, y, tr, te, seed, balance):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 32), layer(32, y.shape[1]), layer(d, y.shape[1])]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (320, 256)) for h in tr]))
    mu = tensor(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    bias = tensor(np.stack([y[h].mean(0) for h in tr])[:, None]).clamp(0.0001, 0.9999)
    bias[:, :, 1] = bias[:, :, 1] / bias[:, :, 0]
    bias = torch.cat([bias[:, :, :2].logit(), bias[:, :, 2:11].log(), bias[:, :, 11:].logit()], 2)
    x = tensor(x)
    y = tensor(y)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c + bias

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = run(ix, params, True)
        b = y[ix]
        binary = F.binary_cross_entropy_with_logits(logits[:, :, :2], b[:, :, :2], reduction="none")
        exact = -(b[:, :, 2:11] * F.log_softmax(logits[:, :, 2:11], 2)).sum()
        direct = F.binary_cross_entropy_with_logits(logits[:, :, 11], b[:, :, 11], reduction="sum")
        loss = direct + exact + binary[:, :, 0].sum() + (binary[:, :, 1] * b[:, :, 0]).sum() * (6 if balance else 1)
        (loss / 256).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 160)
    with torch.no_grad():
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te]))
        logits = run(ids, avg, False)
        pred = (
            torch.cat([logits[:, :, :2].sigmoid(), logits[:, :, 2:11].softmax(2), logits[:, :, 11:].sigmoid()], 2)
            .cpu()
            .numpy()
        )
        out = np.zeros((n, *y.shape), "f")
        for v, h, a in zip(out, te, pred, strict=True):
            v[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    s = a["s"]
    cell = a["cell"]
    hit = (cell > 0).astype("f")
    first = a["y"][:, 0]
    y = np.c_[hit, first, np.eye(9)[cell], first].astype("f")
    bank = dict(s=s, w=a["w"], p=a["p"], cell=cell)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "balance", "compact"):
            x = make("base" if mode == "base" else "full")
            if mode == "compact":
                x = np.c_[x[:, :30], a["edge"], a["project"], a["now"], a["aim"]].astype("f")
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, mode == "balance").sum(0) for seed in (562, 563)], 0)
            bank[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
