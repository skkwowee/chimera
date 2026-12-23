"""Series cross-fitting inside each outer training fold. Train separate
binary heads jointly. Prediction time is +16. Event times only define targets."""

import numpy as np
from crocoitepivotchain16 import labels
from crocoitepivotnet16 import degrees
from crocoiterolealert16 import timing
from crocoitewhonet16 import ROOT, at, development, g, layout, sample, tensor, torch
from crocoitewhospace16 import geometry
from crocoitewhowindow16 import FILE as WINDOW

FILE = ROOT / "crocoiterescuenet-nested-local.npz"
F = torch.nn.functional
NAMES = ["death", "trade", "before", "late", "early", "aim", "joint", "reply", "line"]


def targets(z, w, slot):
    with np.load(WINDOW) as f:
        np.testing.assert_array_equal(w, f["w"])
        np.testing.assert_array_equal(slot, f["slot"])
        first = f["first"]
    enemy, victim = timing(z)
    end = np.minimum(z["remaining"], z["plant"] - z["t"] - 1)
    death = victim[w] <= np.minimum(80, end[w])
    line = (first <= 80) & (first < enemy[w])
    before = line & (first < victim[w])
    aim = np.zeros(len(w), bool)
    for h in (32, 48, 64, 80):
        a = at(z, h)
        aim |= before & (first == h) & (degrees(a)[w, slot, z["i"][w]] < 20) & (a[w, slot, 14] <= 0)
    code = labels(z, w)
    trade = code == 0
    return np.c_[
        death, trade, before, line & ~before, before & (first <= 48), aim, before & trade, code != 3, line
    ].astype("f")


def features(z, w, slot, pos, group, xx):
    make, _, _ = geometry(z, w, slot, pos, group, xx)
    i, j = z["i"][w], z["j"][w]

    def duel(h):
        a = at(z, h)
        angle = degrees(a)
        return np.c_[
            a[w, i, 5],
            a[w, j, 5],
            a[w, i, 8].clip(0, 30),
            a[w, j, 8].clip(0, 30),
            a[w, i, 14] > 0,
            a[w, j, 14] > 0,
            np.exp(-angle[w, i, j] / 10),
            np.exp(-angle[w, j, i] / 10),
            np.linalg.norm(a[w, i, :3] - a[w, j, :3], axis=1),
        ]

    now, old = duel(16), duel(-1)

    def arm(mode):
        a = make(mode)
        if mode in ("wrong", "mute", "stale", "blind", "noshot", "still"):
            a = np.c_[xx[mode], a[:, xx["full"].shape[1] :]]
        f = now if mode != "past" else old
        if mode == "noduel":
            f = 0 * f
        return np.c_[a, f].astype("f")

    return arm


def fit(x, y, tr, te, seed):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 32), layer(32, y.shape[1]), layer(d, y.shape[1])]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (180, 128)) for h in tr]))
    mu = tensor(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    x = tensor(x)
    y = tensor(y)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(run(ix, params, True), y[ix], reduction="sum")
        (loss / 128).backward()
        opt.step()
        if step >= 90:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 90)
    with torch.no_grad():
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te]))
        pred = run(ids, avg, False).sigmoid().cpu().numpy()
        out = np.zeros((n, *y.shape), "f")
        for v, h, a in zip(out, te, pred, strict=True):
            v[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    arm = features(z, w, slot, pos, group, xx)
    keep = masks["hidden"]
    y = targets(z, w, slot)[keep]
    print(len(y), y.sum(0), flush=True)
    s = w[keep]
    series = d.series.to_numpy()[z["r"][s]]
    inner = (
        np.random.default_rng(719).permutation(len(np.unique(series)))[np.unique(series, return_inverse=True)[1]] % 3
    )
    save = dict(w=s, slot=slot[keep], y=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        outer = tr[:, s]
        test = te[:, s]
        train = np.concatenate([outer & (inner != j) for j in range(3)])
        valid = np.concatenate([test | (outer & (inner == j)) for j in range(3)])
        assert not (train & valid).any()
        for a, h, t in zip(train, valid, np.tile(test, (3, 1)), strict=True):
            # Map holdout can share series across maps by design.
            inner_eval = h & ~t if split == "maps" else h
            assert not np.intersect1d(series[a], series[inner_eval]).size
        for mode in (
            "full",
            "zero",
            "swap",
            "noduel",
            "past",
            "sequence",
            "still",
            "wrong",
            "stale",
            "mute",
            "blind",
            "noshot",
            "single",
        ):
            if split != "strict" and mode not in ("full", "zero", "swap", "noduel", "single"):
                continue
            x = arm(mode)[keep]
            label = y if mode != "single" else y[:, 2:3]
            p = np.mean([fit(x, label, train, valid, k) for k in (431, 432, 433)], 0)
            p = p.reshape(3, len(tr), len(s), -1).sum(0) / np.where(test, 3, 1)[:, :, None]
            save[split + "_" + mode] = p.astype("f")
            print(split, mode, p[test].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
