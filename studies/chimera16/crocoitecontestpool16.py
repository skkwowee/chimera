"""Nested player survival estimates as inputs to a compact ordered model.
Every training feature is predicted on an inner held series."""

import numpy as np
from crocoitecontestjoint16 import INNER, TEN, development, g, sample
from crocoitecontestpath16 import ROOT, F, tensor, torch
from crocoitecontestscore16 import read

FILE = ROOT / "crocoitecontestpool-stack-local.npz"


def compact(z, a, inner, outer):
    s, h, u, i, q, v = [a[k] for k in ("s", "h", "u", "i", "q", "v")]
    n = len(s)
    ix = np.arange(n)
    x = z["x"][s, np.searchsorted(z["off"], h)]
    live = x[:, :, 5] > 0
    role = (np.arange(10) == i[:, None]) | (np.arange(10) == u[:, None])
    features = []
    for p in (i, u):
        team = live & (np.arange(10) // 5 == p[:, None] // 5)
        features.extend([team.sum(1), x[ix, p, 5] / 100, x[ix, p, 7] / 4500, (x[:, :, 5] * team).sum(1) / 500])
    core = np.column_stack([h, u < 5, *features]).astype("f")
    field = np.zeros((len(inner), n, 10), "f")
    field[:, q, v] = np.where(inner > 0, inner, outer[None, :])
    results = []
    for p in (i, u):
        pool = live & ~role & (np.arange(10) // 5 == p[:, None] // 5)
        own = field[:, ix, p]
        rest = field * pool[None, :, :]
        high = rest.max(2)
        results.append(np.stack([own, high, rest.sum(2), 1 - np.prod(1 - rest, axis=2)], 2))

    def make(mode):
        blocks = [np.broadcast_to(core, (len(inner), *core.shape))]
        for f in results:
            w = f.copy()
            if mode == "duel":
                w[:, :, 1:] = 0
            if mode == "outside":
                w[:, :, 0] = 0
            if mode == "base":
                w *= 0
            if mode == "total":
                w[:, :, 0] += w[:, :, 2]
                w[:, :, 1:] = 0
            blocks.append(w)
        return np.concatenate(blocks, axis=2)

    return make


def fit(x, y, tr, te, seed, widths):
    torch.manual_seed(seed)
    n = len(tr)

    def layer(d, k):
        return torch.nn.Parameter(torch.randn(n, d, k, device="cuda") / np.sqrt(d))

    params = [layer(x.shape[2] + 1, 24), layer(24, y.shape[1]), layer(x.shape[2] + 1, y.shape[1])]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=1.0, fused=True)
    avg = [torch.zeros_like(p) for p in params]
    mu = tensor(np.stack([x[j, b].mean(0) for j, b in enumerate(tr)])[:, None])
    sd = tensor(np.stack([x[j, b].std(0) for j, b in enumerate(tr)])[:, None]).clamp_min(0.01)
    prior = tensor(np.stack([y[b].mean(0) for b in tr])[:, None]).clamp_min(1e-5).log()
    x, y = tensor(x), tensor(y)
    rng = np.random.default_rng(seed)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(b), (280, 128)) for b in tr]))

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[torch.arange(n, device="cuda")[:, None], ix] - mu) / sd).clamp(-4, 4)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return (F.dropout(F.silu(z @ a), 0.2, training) @ b + z @ c + prior).split(widths, 2)

    for step, ix in enumerate(draw.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = run(ix, params, True)
        loss = -(torch.cat([p.log_softmax(2) for p in logits], 2) * y[ix]).sum() / 128
        loss.backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for p, w in zip(avg, params, strict=True):
                    p.add_(w / 140)
    with torch.no_grad():
        out = np.empty((len(y), y.shape[1]), "f")
        ids = tensor(np.stack([np.resize(np.flatnonzero(b), te.sum(1).max()) for b in te]))
        prob = torch.cat([p.softmax(2) for p in run(ids, avg, False)], 2).cpu().numpy()
        for b, p in zip(te, prob, strict=True):
            out[b] = p[: b.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = read()
    s = a["s"]
    save = {key: a[key] for key in ("s", "h", "u", "i")}
    win = d.win.to_numpy()[z["r"][s]].astype(int)
    y = np.column_stack([np.eye(8)[a["path"]], np.eye(11)[a["margin"]], np.eye(2)[win]]).astype("f")
    with np.load(INNER) as nested, np.load(TEN) as f:
        for key in ("q", "v"):
            a[key] = nested[key]
        for key in ("s", "h", "q", "v", "u"):
            np.testing.assert_array_equal(f[key], a[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            inner = nested[split]
            np.testing.assert_array_equal(inner > 0, tr[:, s[a["q"]]])
            make = compact(z, a, inner, f[split + "_full"][:, 0])
            for mode in ("full", "duel", "outside", "total", "base", "direct"):
                if split != "strict" and mode in ("outside", "base"):
                    continue
                x = make(mode)
                direct = mode == "direct"
                p = np.mean(
                    [
                        fit(x, y[:, :8] if direct else y, tr[:, s], te[:, s], seed, [8] if direct else [8, 11, 2])
                        for seed in (325, 326)
                    ],
                    0,
                )
                save[split + "_" + mode] = p
                print(split, mode, p.mean(0)[:8], flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
