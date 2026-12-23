"""Separate first-event timing bins and follow-up paths. The observed
edge and event time supervise training rows only. Test predictions
marginalize all candidate edges and delay bins."""

import numpy as np
from crocoiteberylnet16 import ROOT, build, context, development, edges, g, sample, targets, torch, update
from torch.nn import functional as F

FILE = ROOT / "crocoiteberylbranch-follow-local.npz"


def tensor(x):
    return torch.as_tensor(x, device="cuda")


def fit(x, valid, y, clock, tr, te, mode):
    n = len(tr)
    torch.manual_seed(783)
    rng = np.random.default_rng(783)

    def layer(i, j):
        return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") / i**0.5)

    width = x.shape[1] + 1
    params = [
        layer(width, 24),
        layer(24, 10),
        layer(width, 10),
        torch.nn.Parameter(torch.zeros(n, 4, 6, device="cuda")),
    ]
    avg = [torch.zeros_like(v) for v in params]
    opt = torch.optim.AdamW(params, lr=0.008, weight_decay=1.1, fused=True)
    batch = 96
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (240, batch)) for h in tr]))
    mu = tensor(np.stack([x[t].mean(0) for t in tr])[:, None])
    sd = tensor(np.stack([x[t].std(0) for t in tr])[:, None]).clamp_min(0.05)
    freq = np.c_[tr @ np.eye(6)[y], tr @ np.eye(4)[clock]]
    prior = tensor(np.log(freq + 1).astype("f"))[:, None]
    obs, delay, allowed, features = map(tensor, (y, clock, valid, x))

    def run(ix, pars, train):
        a, b, c, d = pars
        h = ((features[ix] - mu) / sd).clamp(-4, 4)
        h = torch.cat([h, torch.ones_like(h[:, :, :1])], 2)
        raw = F.dropout(F.silu(h @ a), 0.35, train) @ b + h @ c + prior
        shift = d[:, None] * (mode != "untimed")
        branch = (raw[:, :, :6].unsqueeze(2) + shift).masked_fill(~allowed[ix].unsqueeze(2), -100)
        return branch, raw[:, :, 6:]

    for k, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        branch, time = run(ix, params, True)
        index = delay[ix].flatten()
        select = branch.flatten(0, 1)[torch.arange(len(index), device="cuda"), index]
        loss = F.cross_entropy(select, obs[ix].flatten(), reduction="sum") + 0.5 * F.cross_entropy(
            time.flatten(0, 1), index, reduction="sum"
        )
        (loss / batch).backward()
        opt.step()
        if k >= 120:
            with torch.no_grad():
                for u, v in zip(avg, params, strict=True):
                    u.add_(v / 120)
    out = np.zeros((len(x), 6), "f")
    with torch.no_grad():
        ids = [np.flatnonzero(h) for h in te]
        for lo in range(0, max(map(len, ids)), 1024):
            idx = np.stack([np.resize(v[lo : lo + 1024], 1024) for v in ids])
            branch, time = run(tensor(idx), avg, False)
            pred = (branch.softmax(-1) * time.softmax(-1).unsqueeze(3)).sum(2).cpu().numpy()
            for h, v in zip(ids, pred, strict=True):
                take = h[lo : lo + 1024]
                out[take] = v[: len(take)]
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = update(z, targets(z), 32)
    s = b["s"]
    direct, support = build(z, b, make)
    i, e = np.where(b["valid"])
    observed = b["firstedge"][i] == e
    y = b["branch"][i].astype(np.int64)
    clock = np.searchsorted([32, 80, 144], b["lag"][i]).astype(np.int64)
    p, w = edges()
    live = z["x"][s, 8, :, 5] > 0
    team = live.reshape(-1, 2, 5).sum(2)
    reply = team[i, w[e] // 5] > 1
    helper = team[i, p[e] // 5] > 1
    valid = np.stack([np.ones(len(i), bool), reply, reply, reply & helper, reply, reply & helper], 1)
    assert valid[observed, y[observed]].all()
    out = dict(i=i, e=e, s=s)
    fixed = np.c_[context(z, b)[i], p[e] < 5, helper, reply, direct[i, e]].astype("f")
    lookup = {k: support(k)[i, e] for k in ("project", "wrong", "static", "reverse")}
    lookup["untimed"] = lookup["project"]
    lookup["mute"] = lookup["project"] * 0
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, v in lookup.items():
            if split != "strict" and mode in ("wrong", "reverse"):
                continue
            out[split + "_" + mode] = fit(np.c_[fixed, v], valid, y, clock, tr[:, s[i]] & observed, te[:, s[i]], mode)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
