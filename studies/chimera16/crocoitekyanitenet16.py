"""Compete every live ordered duel against no qualifying death.
Use the Lapis opening prefix. Soft labels split simultaneous deaths."""

import numpy as np
from crocoitelapisnet16 import LABEL, ROOT, build, development, g, sample
from crocoitereliefprior16 import F, tensor, torch

FILE = ROOT / "crocoitekyanitenet-local.npz"


def truth(a):
    k = a["kill"].reshape(-1, 40)
    valid = (k == k.min(1, keepdims=True)) & (k < 999)
    mass = valid / valid.sum(1, keepdims=True).clip(1)
    trade = a["trade"].reshape(-1, 40)
    return np.stack([mass * (1 - trade), mass * trade], 2).astype("f")


def fit(x, y, tr, te, seed, independent=False):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[-1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 32), layer(32, y.shape[2]), layer(d, y.shape[2])]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (320, 12)) for h in tr]))
    w = tr.astype("f")
    w /= w.sum(1, keepdims=True)
    mean = w @ x.mean(1)
    var = w @ (x * x).mean(1) - mean**2
    mu = tensor(mean[:, None])
    sd = tensor(np.sqrt(var.clip(0.0001))[:, None])
    prob = w @ y.mean(1)
    base = 1 - prob if independent else 1 - prob.sum(1, keepdims=True) * x.shape[1]
    bias = tensor(np.log(prob.clip(1e-6) / base.clip(0.01))[:, None])
    x = tensor(x)
    y = tensor(y)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix].flatten(1, 2) - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        logits = F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c + bias
        return logits.reshape(n, ix.shape[1], -1)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = run(ix, params, True)
        target = y[ix].flatten(2)
        if independent:
            loss = F.binary_cross_entropy_with_logits(logits, target, reduction="sum")
        else:
            loss = (F.pad(logits, (0, 1)).logsumexp(2) - (target * logits).sum(2)).sum()
        (loss / 12).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 160)
    with torch.no_grad():
        out = np.zeros(tuple(y.shape), "f")
        assert (te.sum(0) == 1).all()
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te]))
        preds = []
        for batch in ids.split(12, 1):
            logits = run(batch, avg, False)
            p = logits.sigmoid() if independent else F.pad(logits, (0, 1)).softmax(2)[:, :, :-1]
            preds.append(p.cpu().numpy())
        for h, a in zip(te, np.concatenate(preds, 1), strict=True):
            out[h] = a[: h.sum()].reshape(-1, out.shape[1], out.shape[-1])
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, make = build(z)
    s = out["s"]
    np.testing.assert_array_equal(out["q"], np.repeat(np.arange(len(s)), 40))
    with np.load(LABEL) as a:
        y = truth(a)
        out["time"] = a["kill"].reshape(-1, 40)
    out["target"] = y
    print(y.sum((0, 1)), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("mute", "full", "base", "wrong", "solo", "reverse", "binary", "simple", "silent", "stale"):
            if split != "strict" and mode in ("reverse", "silent", "stale"):
                continue
            x = make("mute" if mode in ("binary", "simple") else mode)
            if mode not in ("full", "silent", "stale"):
                x[:, -48:-12] = 0
            target = y.sum(2, keepdims=True) if mode == "simple" else y
            out[split + "_" + mode] = fit(x.reshape(len(s), 40, -1), target, tr[:, s], te[:, s], 647, mode == "binary")
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
