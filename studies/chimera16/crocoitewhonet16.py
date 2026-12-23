"""First returner and no response. Ties split credit."""

import numpy as np
from crocoitepivottransfer16 import ROOT, at, build, cohort, development, g, sample, tensor, torch
from crocoiterolealert16 import k

FILE = ROOT / "crocoitewhonet-first-local.npz"
F = torch.nn.functional


def layout(z):
    b, r, u, xx, w, y, take, masks = build(z)
    a = at(z, 16)
    slots = np.arange(10)
    ally = (
        (a[:, :, 5] > 0)
        & z["live"]
        & (slots // 5 == z["j"][:, None] // 5)
        & (slots != z["j"][:, None])
        & cohort(z)[:, None]
    )
    row, slot = np.where(ally)
    np.testing.assert_array_equal(row, w)
    np.testing.assert_array_equal(slot[take], u)
    clock = (100 * z["r"][row].astype(np.int64) + 10 * slot + z["i"][row]) * 10**7 + z["t"][row]
    log = k.events()["pair"]
    first = np.append(log, 10**17)[np.searchsorted(log, clock + 17)] - clock
    end = np.minimum.reduce([np.full(len(w), 256), z["remaining"][w], z["plant"][w] - z["t"][w] - 1])
    delay = np.where(first <= end, first, np.inf)
    np.testing.assert_array_equal(np.isfinite(delay), y)
    unique, group, count = np.unique(w, return_inverse=True, return_counts=True)
    assert count.max() == 4
    col = np.arange(len(w)) - np.repeat(np.cumsum(count) - count, count)
    pos = np.full((len(unique), 4), -1)
    pos[group, col] = np.arange(len(w))

    def pack(mask):
        ok = (pos >= 0) & mask[pos]
        t = np.where(ok, delay[pos], np.inf)
        credit = (t == t.min(1, keepdims=True)) & np.isfinite(t)
        mass = credit / credit.sum(1, keepdims=True).clip(1)
        return ok, mass, t

    observed = pack(masks["opening"])
    ids = np.flatnonzero(observed[0].any(1))
    np.testing.assert_array_equal(pos[ids][observed[0][ids]], take)
    return b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks


def fit(x, pos, group, train, test, ids, visible, actual, seed, mode):
    ok, mass, _ = actual
    tr = train & ok.any(1)
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / (a**0.5))

    pars = [layer(d, 20), layer(20, 2), layer(d, 2)]
    opt = torch.optim.AdamW(pars, lr=0.007, weight_decay=1.0, fused=True)
    avg = [torch.zeros_like(v) for v in pars]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (180, 96)) for h in tr]))
    select = train[:, group] & ok[pos >= 0]
    mu = tensor(np.stack([x[h].mean(0) for h in select])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in select])[:, None]).clamp_min(0.05)
    array = tensor(x[pos.clip(0)])
    allowed = tensor(ok)
    outcome = tensor(mass.astype("f"))

    def run(ix, mask, params, training):
        a, b, c = params
        z = ((array[ix].flatten(1, 2) - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        p = (F.dropout(F.silu(z @ a), 0.35, training) @ b + z @ c).reshape(n, -1, 4, 2)
        v = p[:, :, :, 0].masked_fill(~mask, -90)
        h = v if mode == "joint" else p[:, :, :, 1].masked_fill(~mask, -90)
        return v, torch.logsumexp(h, 2) - 2

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v, h = run(ix, allowed[ix], pars, True)
        y = outcome[ix]
        loss = -(v.log_softmax(2) * y).sum() + F.binary_cross_entropy_with_logits(h, y.sum(2), reduction="sum")
        (loss / 96).backward()
        opt.step()
        if step >= 90:
            with torch.no_grad():
                for a, b in zip(avg, pars, strict=True):
                    a.add_(b / 90)
    with torch.no_grad():
        te = test[:, ids]
        j = tensor(np.stack([np.resize(ids[m], te.sum(1).max()) for m in te]))
        v, h = run(j, tensor(visible)[j], avg, False)
        p = torch.cat([v.softmax(2), h.sigmoid()[:, :, None]], 2).cpu().numpy()
        out = np.zeros((len(ids), 5))
        for mask, a in zip(te, p, strict=True):
            out[mask] = a[: mask.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    visible = pack(masks["opening"])[0]
    copy = xx["sequence"].copy()
    copy[:, 33:42] = copy[:, 42:51] = copy[:, 18:27]
    xx["copy"] = copy
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "full",
            "joint",
            "hidden",
            "wrong",
            "stale",
            "sequence",
            "copy",
            "mute",
            "blind",
            "noshot",
            "still",
        ):
            if split != "strict" and mode in ("mute", "blind", "noshot", "still"):
                continue
            x = xx.get(mode, xx["full"]).astype("f")
            labels = pack(masks["hidden" if mode == "hidden" else "all"])
            p = np.mean(
                [
                    fit(x, pos, group, tr[:, unique], te[:, unique], ids, visible, labels, seed, mode)
                    for seed in (215, 216, 217)
                ],
                0,
            )
            b[split + "_" + mode] = p
            print(split, mode, p[:, 4].mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
