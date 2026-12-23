"""Isolate the role of eventual winner supervision on identical time bins.
Group the two plant leaves and two open leaves inside the likelihood."""

import numpy as np
from crocoiteracenet16 import ROOT, cohort, development, g, labels, sample, setup, tensor, torch, updated

FILE = ROOT / "crocoiteracematch-label-local.npz"

F = torch.nn.functional


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / (a**0.5))

    hidden, head, skip = layer(d, 32), layer(32, 15), layer(d, 15)
    params = [hidden, head, skip]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (280, 128)) for h in tr]))
    mu = tensor(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    x = tensor(x)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c

    def prob(p):
        return torch.cat([p[:, :, :14].softmax(2), p[:, :, 14:].sigmoid()], 2)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = run(ix, params, True)
        label = y[ix]
        target = label % 2
        direct = F.binary_cross_entropy_with_logits(p[:, :, 14], target.float(), reduction="sum")
        if mode == "direct":
            loss = direct
        elif mode.startswith("grouped"):
            log = p[:, :, :14].log_softmax(2)
            ix = label.unsqueeze(2)
            hit = log.gather(2, ix)
            peer = log.gather(2, ix ^ 1)
            loss = -torch.where(ix % 4 < 2, torch.logaddexp(hit, peer), hit).sum()
        else:
            loss = F.cross_entropy(p[:, :, :14].flatten(0, 1), label.flatten(), reduction="sum")
        (loss / 128).backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 140)
    with torch.no_grad():
        width = te.sum(1).max()
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), width) for h in te]))
        raw = run(ids, avg, False)
        p = prob(raw).cpu().numpy()
        out = np.zeros((len(y), 15))
        for h, a in zip(te, p, strict=True):
            out[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, _, _, lag = setup(z)
    x = updated(d, z)[cohort(z)].astype("f")
    y = tensor(labels(d, z, b, lag))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("grouped", "repeat", "grouped_repeat", "direct"):
            seeds = (581, 582, 583) if "repeat" in mode else (421, 422, 423)
            p = np.mean([fit(x, y, tr, te, s, mode) for s in seeds], 0)
            b[split + "_" + mode] = p[:, -1:] if mode == "direct" else p[:, :14]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
