"""Forecast opposing gun deaths over two seconds for every living actor.
A shared choice model distributes mass over opponents and no gun death."""

import numpy as np
from crocoiteeuclaseflankdata16 import labels, rotate
from crocoiteeuclaseflanknet16 import DATA, ROOT, development, g, sample, torch
from crocoiteeuclaseflankteam16 import make
from crocoitefeednet16 import degrees

FILE = ROOT / "crocoiteeuclaseflankten-local.npz"
MODES = ("static", "move", "rich", "hit", "cue", "wrong")


def expand(z, b):
    x = z["x"][b["s"], 4]
    q, p = np.where(x[:, :, 5] > 0)
    s = b["s"][q]
    v = 5 * (1 - p[:, None] // 5) + np.arange(5)
    row = np.arange(len(q))[:, None]
    u = p[:, None]
    live = x[q[:, None], v, 5] > 0
    y, lag, _, _ = labels(z, s, p, v, live)
    focus = p == b["p"][q]
    np.testing.assert_array_equal(y[focus], b["y"])
    r = dict(s=s, v=v, p=p, live=live, y=y, order=rotate(live)[:, :5], fresh=b["fresh"][q], stale=b["stale"][q])
    for name, i in (("now", 4), ("prev", 2), ("old", 1)):
        a = z["x"][b["s"], i]
        angle = degrees(a)
        k = q[:, None]
        dist = np.linalg.norm(a[k, v, :3] - a[k, u, :3], axis=2)
        aim = angle[k, v, u]
        line = z["view"][s, i - 1][row, v, u]
        sight = line & (aim <= 45) & (a[k, v, 14] <= 0)
        r[name] = np.stack([dist, aim, sight, angle[k, u, v], line], 2)
    r["own"] = r["now"][:, :, 0]
    r["bearing"] = r["now"][:, :, 1]
    return r, q, focus


def train(x, y, mask, tr, te, seed):
    def gpu(x):
        return torch.as_tensor(x, device="cuda")

    n = len(tr)
    rng = np.random.default_rng(seed)
    xx = gpu(x.astype("f"))
    yy = gpu(y.astype("f"))
    ok = gpu(mask)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (420, 128)) for t in tr]))
    w = torch.nn.Parameter(torch.zeros(n, x.shape[2], 1, device="cuda"))
    opt = torch.optim.AdamW([w], lr=0.065, weight_decay=0.02, fused=True)
    avg = torch.zeros_like(w)

    def logits(idx, w):
        v = (xx[idx].flatten(1, 2) @ w).reshape(*idx.shape, 5) - 3
        return v.masked_fill(~ok[idx], -50)

    for j, idx in enumerate(draws.unbind(1)):
        v = logits(idx, w)
        loss = (v.exp().sum(2).log1p() - (v * yy[idx]).sum(2)).sum() / 128
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j >= 210:
            avg += w.detach() / 210
    out = np.zeros(len(x))
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 256, axis=1):
        a = logits(gpu(part), avg).exp().sum(2)
        out[part] = (a / (1 + a)).cpu().numpy()
    assert (te.sum(0) == 1).all() and np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(DATA) as a:
        b = dict(a)
    r, q, focus = expand(z, b)
    s = r["s"]
    team = make(r)
    flag = np.stack([np.broadcast_to(focus[:, None], r["live"].shape), r["v"] == b["p"][q, None]], 2)
    base = team["rich"]
    wrong = np.take_along_axis(team["hit"][:, :, -4:], r["order"][:, :, None], axis=1)
    bank = dict(
        static=base[:, :, :5],
        move=base[:, :, :7],
        rich=base,
        hit=team["hit"],
        cue=team["cue"],
        wrong=np.dstack([base, wrong]),
    )
    out = dict(q=q, p=r["p"], focus=focus, y=r["y"].any(1))
    print("actors", len(q), out["y"].sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            x = np.dstack([bank[mode], flag])
            out[split + "_" + mode] = np.mean(
                [train(x, r["y"], r["live"], tr[:, s], te[:, s], seed) for seed in (7731, 9731)], axis=0
            )
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
