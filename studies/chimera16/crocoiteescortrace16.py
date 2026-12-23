"""A masked six-class pickup race. Split the log likelihood into
recovery and conditional collector to diagnose improvements."""

import numpy as np
from crocoiteescortfetch16 import ROOT, data, development, g, sample, torch
from crocoiterescuenet16 import F, tensor

FILE = ROOT / "crocoiteescortrace-prob-local.npz"


def fit(raw, live, y, tr, te, seed):
    torch.manual_seed(seed)
    n = len(tr)

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    d = raw.shape[2] + 1
    params = [layer(d, 24), layer(24, 2), layer(d, 2)]
    opt = torch.optim.AdamW(params, lr=0.008, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(v) for v in params]
    mu = tensor(np.stack([raw[t][live[t]].mean(0) for t in tr])[:, None])
    sd = tensor(np.stack([raw[t][live[t]].std(0) for t in tr])[:, None]).clamp_min(0.01)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(t), (320, 128)) for t in tr]))
    raw = tensor(raw)
    mask = tensor(live.astype("f"))
    target = tensor(y.astype(np.int64))

    def run(ids, p, train):
        x = ((raw[ids].flatten(1, 2) - mu) / sd).clamp(-5, 5)
        x = torch.cat([x, torch.ones_like(x[:, :, :1])], 2)
        v = F.dropout(F.silu(x @ p[0]), 0.3, train) @ p[1] + x @ p[2]
        v = v.reshape(n, -1, 5, 2)
        logits = v - 1000 * (1 - mask[ids][:, :, :, None])
        picked = logits[:, :, :, 0].log_softmax(2)
        recover = torch.logsumexp(logits[:, :, :, 1], 2) - 2
        return torch.cat([picked + F.logsigmoid(recover)[:, :, None], F.logsigmoid(-recover)[:, :, None]], 2)

    for step, ids in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = F.nll_loss(run(ids, params, True).flatten(0, 1), target[ids].flatten(), reduction="sum") / 128
        loss.backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 160)
    with torch.no_grad():
        pred = np.zeros((len(raw), 6))
        for lo in range(0, te.sum(1).max(), 256):
            ids = tensor(np.stack([np.resize(np.flatnonzero(t), lo + 256)[lo:] for t in te]))
            for t, p in zip(te, run(ids, avg, False).exp().cpu().numpy(), strict=True):
                j = np.flatnonzero(t)[lo : lo + 256]
                pred[j] = p[: len(j)]
    np.testing.assert_allclose(pred.sum(1), 1, atol=1e-5)
    return pred


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = data(z)
    u, r, w = b["u"], b["r"], b["w"]
    live = z["x"][u, 4, :5, 5] > 0
    y = np.where(b["wait"] <= 320, b["who"], 5)
    bank = dict(u=u, y=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("nav", "move", "full", "past", "swap", "speed", "aim", "travel"):
            if split != "strict" and mode in ("swap", "speed"):
                continue
            v = make("move" if mode in ("speed", "aim", "travel") else mode)
            if mode == "speed":
                v[:, -13:-8] = 0
            if mode == "aim":
                v[:, [-14, -13, -10, -9]] = 0
            if mode == "travel":
                v[:, [-12, -11]] = 0
            x = np.zeros((*live.shape, v.shape[1]), "f")
            x[r, w] = v
            bank[split + "_" + mode] = fit(x, live, y, tr[:, u], te[:, u], 548)
        print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
