"""Share a neural scorer across all live ordered pairs, conditional on an opening."""

import numpy as np
import torch
from crocoiteeuclaselyonlink16 import folds, pairs
from crocoiteeuclasenimesfit16 import data, path, pop, read, sat, store, weave
from crocoiteeuclaseoxfordpool16 import store as ox


def features(a):
    f = read("field", pop)
    z = read("field", sat)
    p = read("peek", path)
    ray = read("ray", pop)
    s = f["sender"]
    i = a["i"]
    e, back, *_ = pairs(a)
    rev = np.empty_like(i)
    rev[e] = back
    rev[back] = e
    share = np.c_[f["near"], f["clear"], f["focus"], f["focus"] * f["clear"], f["avail"][s], z["align"][:, -1]]
    fixed = np.c_[f["space"][s, :8], share]
    history = np.c_[z["speed"], z["delta"], z["wall"][:, :3], z["align"][:, -2], f["past"][s], f["assist"][s, :2]]
    slots = read("features", ox)

    def motion(line):
        return np.c_[line[:, :2].mean(1), line[:, 2:].mean(1), line.mean(1) * f["focus"]]

    corner = np.c_[p["line"].mean((1, 2)), (p["free"] & ~p["line"]).mean((1, 2))]

    def two(x):
        return np.c_[x, x[rev]]

    def orient(x):
        out = np.empty((len(i), x.shape[-1]), "f")
        out[e] = x[:, 0]
        out[back] = x[:, 1]
        return out

    return dict(
        state=two(fixed),
        history=two(history),
        motion=two(motion(ray["drift"])),
        lag=two(motion(read("lag", pop)["lag"])),
        wrong=two(motion(ray["wrong"])),
        corner=two(corner),
        other=two(corner[z["other"]]),
        sound=two(orient(slots["sound"])),
        swap=two(orient(slots["swap"])),
    )


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def fit(a, x, tr, te, seed, steps, units=24):
    torch.manual_seed(seed)
    i = a["i"]
    cases = np.flatnonzero(a["yes"])
    rows = np.flatnonzero(a["yes"][i])
    order = rows[np.argsort(i[rows], kind="stable")]
    h = np.searchsorted(cases, i[order])
    cnt = np.bincount(h)
    slot = np.arange(len(order)) - np.repeat(cnt.cumsum() - cnt, cnt)
    idx = np.full((len(cnt), cnt.max()), len(order))
    idx[h, slot] = np.arange(len(order))
    target = (a["actor"][i[order]] == a["u"][order]) & (a["victim"][i[order]] == a["v"][order])
    np.testing.assert_array_equal(np.bincount(h, target), 1)
    idx = torch.as_tensor(idx, device="cuda")
    true = torch.as_tensor(np.flatnonzero(target), device="cuda")
    r = a["r"][cases]
    weights = tr[:, cases] / np.bincount(r)[r]
    weights /= weights.sum(1, keepdims=True)
    scale = gpu(weights[:, h] / cnt[h])
    weights = gpu(weights)
    d = x.shape[1]
    X = gpu(x)
    X0 = X[order]
    out = {t: np.zeros(len(i)) for t in steps}
    for start in range(0, len(tr), 16):
        w = weights[start : start + 16]
        n = len(w)
        s = scale[start : start + n]
        mu = s @ X0
        std = (s @ X0.square() - mu.square()).clamp_min(0.01).sqrt()
        clean = ((X0 - mu[:, None]) / std[:, None]).clamp(-5, 5)

        def param(size, sd, n=n):
            return torch.nn.Parameter(torch.randn((1, *size), device="cuda").repeat(n, 1, 1) * sd)

        layer = param((d, units), 0.4 / np.sqrt(d))
        bias = param((1, units), 0.1)
        last = param((units, 1), 0.25 / np.sqrt(units))
        opt = torch.optim.AdamW([layer, bias, last], lr=0.015, weight_decay=0.03)
        test = np.flatnonzero((te[i] >= start) & (te[i] < start + n))
        local = torch.as_tensor(te[i[test]] - start, device="cuda")
        for epoch in range(1, max(steps) + 1):
            opt.zero_grad()
            hidden = torch.nn.functional.silu(clean @ layer + bias)
            raw = (hidden @ last).squeeze(-1)
            logits = torch.nn.functional.pad(raw, (0, 1), value=-1e5)[:, idx]
            loss = ((torch.logsumexp(logits, 2) - raw[:, true]) * w).sum() + 0.008 * (
                layer.square().sum() + last.square().sum()
            )
            loss.backward()
            opt.step()
            if epoch in steps:
                with torch.no_grad():
                    for offset in range(0, len(test), 8192):
                        g = local[offset : offset + 8192]
                        item = test[offset : offset + 8192]
                        batch = ((X[item] - mu[g]) / std[g]).clamp(-5, 5)
                        act = torch.nn.functional.silu(batch[:, None] @ layer[g] + bias[g])
                        out[epoch][item] = (act @ last[g]).flatten().cpu().numpy()
    for t, scores in out.items():
        q = np.exp(scores.clip(-40, 40))
        out[t] = q / np.bincount(i, q)[i]
        assert np.isfinite(out[t]).all()
    return out


def train(key, plans, seeds, steps):
    b, *_ = data()
    a = read("data", weave)
    z = features(a)
    out = {}
    for tag, fields in plans:
        x = np.concatenate([z[k] if not k.startswith("-") else np.zeros_like(z[k[1:]]) for k in fields.split()], 1)
        for k, tr, te in folds(b, a["src"]):
            for seed in seeds:
                for t, p in fit(a, x, tr, te, seed, steps).items():
                    label = k + tag + str(t)
                    out[label] = out.get(label, 0) + p / len(seeds)
            print(tag, k, flush=True)
    np.savez(store(key), **out)


if __name__ == "__main__":
    train(
        "net",
        [("main", "state history motion corner"), ("cue", "state history motion corner sound")],
        [781],
        [20, 50, 100],
    )
