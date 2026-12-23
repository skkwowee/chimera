"""Learn two successive casualties in a fixed window, without revealing
future identity or time to the model. Tie on either tick is its own class."""

import numpy as np
from crocoitebondrace16 import development, features, g, sample, target
from crocoitefrontten16 import ROOT, torch
from crocoiterescuenet16 import F, tensor

FILE = ROOT / "crocoiteforknet-path-local.npz"


def labels(z, horizon=96):
    s, first, lag = target(z)
    key = z["r"].astype(np.int64) * 10**7 + z["t"]
    order = np.argsort(key)
    times = np.r_[key[order], 10**18, 10**18, 10**18]
    pos = np.searchsorted(times, key[s], "right")
    t = times[pos + 1] - key[s]
    stop = np.minimum(horizon, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    j = order[(pos + 1).clip(max=len(order) - 1)]
    i = order[pos.clip(max=len(order) - 1)]
    p = z["p"][s]
    gap = times[pos] - key[s]
    victim = z["w"][i]
    computed = np.select(
        [gap > stop, times[pos] == times[pos + 1], victim == p, z["p"][i] == p, victim // 5 == p // 5],
        [0, 5, 1, 2, 3],
        default=4,
    )
    if horizon == 96:
        np.testing.assert_array_equal(first, computed)
    first = computed
    lag = np.where(first > 0, gap, 999)
    # 0 quiet, 1 own loss, 2 rival loss, 3 own-own, 4 own-rival,
    # 5 rival-own, 6 rival-rival, 7 ties.
    side = np.array([0, 1, 2, 1, 2, 0])[first]
    second = np.where(t <= stop, 1 + (z["w"][j] // 5 != p // 5), 0)
    tie = (first == 5) | ((t <= stop) & (times[pos + 1] == times[pos + 2]))
    path = np.where(tie, 7, np.where(second, 3 + 2 * (side - 1) + second - 1, side))
    nxt = np.where((second > 0) & ~tie, t, 999)
    exact = (nxt < 999) & (z["w"][j] == z["p"][i])
    repeat = (nxt < 999) & (z["p"][j] == z["p"][i])
    assert (lag[nxt < 999] < nxt[nxt < 999]).all()
    return dict(s=s, first=first, lag=lag, path=path, nxt=nxt, exact=exact, repeat=repeat, side=side, second=second)


def fit(x, a, tr, te, seed, mode):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1
    # Heads: first side and delay bin, conditional second side for each
    # first branch, unconditional path, next death identity class.
    groups = [6, 3, 3, 3, 3, 8, 6]
    k = sum(groups)

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 32), layer(32, k), layer(d, k)]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(t), (320, 192)) for t in tr]))
    mu = tensor(np.stack([x[t].mean(0) for t in tr])[:, None])
    sd = tensor(np.stack([x[t].std(0) for t in tr])[:, None]).clamp_min(0.01)
    branch = np.where(a["path"] == 7, 5, np.where(a["side"] == 0, 0, 2 * a["side"] - (a["lag"] <= 32)))
    labels = [branch] + [a["second"]] * 4 + [a["path"], a["first"]]
    y = tensor(np.column_stack(labels).astype(np.int64))
    prior = []
    for j, (label, size) in enumerate(zip(labels, groups, strict=True)):
        mask = branch == j if 1 <= j <= 4 else branch >= 0
        prior.append(np.stack([np.bincount(label[t & mask], minlength=size) + 1 for t in tr]))
    bias = tensor(np.log(np.column_stack(prior))[:, None])
    x = tensor(x)

    def run(ix, pars, training):
        w, u, v = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return (F.dropout(F.silu(z @ w), 0.3, training) @ u + z @ v + bias).split(groups, dim=2)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        outs = run(ix, params, True)
        truth = y[ix].flatten(0, 1)
        loss = 0
        for j, out in enumerate(outs):
            if mode == "direct" and j != 5:
                continue
            term = F.cross_entropy(out.flatten(0, 1), truth[:, j], reduction="none")
            if 1 <= j <= 4:
                term = term * (truth[:, 0] == j)
            loss = loss + term.sum() * (0.35 if j in (5, 6) and mode != "direct" else 1.0)
        (loss / 192).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for w, v in zip(avg, params, strict=True):
                    w.add_(v / 160)
    with torch.no_grad():
        ids = tensor(np.stack([np.resize(np.flatnonzero(t), te.sum(1).max()) for t in te]))
        prob = torch.cat([v.softmax(2) for v in run(ids, avg, False)], 2).cpu().numpy()
        pred = np.zeros((len(x), k), "f")
        for use, v in zip(te, prob, strict=True):
            pred[use] = v[: use.sum()]
    return pred


def train(horizon, file):
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, horizon)
    s = a["s"]
    print(np.bincount(a["path"]), a["exact"].sum(), a["repeat"].sum(), flush=True)
    make = features(z, s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "static", "mute", "direct", "reverse", "wrong"):
            if split != "strict" and mode in ("wrong", "reverse"):
                continue
            a[split + "_" + mode] = fit(make(mode).astype("f"), a, tr[:, s], te[:, s], 163, mode)
            print(split, mode, flush=True)
    np.savez(file, **a)


if __name__ == "__main__":
    train(96, FILE)
