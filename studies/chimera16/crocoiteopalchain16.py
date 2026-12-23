"""Learn residual count distributions conditional on candidate paths."""

import numpy as np
from crocoitegarnetprice16 import MASK, STEP, TABLE, get, project
from crocoiteirispersonal16 import ROOT, degrees, development, events, g, sample, torch
from torch.nn import functional as F

FILE = ROOT / "crocoiteopalchain-count-local.npz"
T, C = np.divmod(np.arange(36), 6)


def minimum(feed):
    a = np.array([0, 1, 0, 2, 1, 1, 0, 0])
    b = np.array([0, 0, 1, 0, 1, 1, 2, 0])
    return np.where(feed[:, None] < 5, a, b), np.where(feed[:, None] < 5, b, a)


def design(z, s, j):
    x = z["x"][s, j]
    live = x[:, :, 5] > 0
    line = z["view"][s, j - 1] & (x[:, :, 14, None] <= 0)
    aim = np.exp(-degrees(x) / 12) * line
    gap = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    enemy = (np.arange(10)[:, None] // 5 != np.arange(10) // 5) & live[:, :, None] & live[:, None, :]
    near = np.exp(-gap / 750) * enemy
    clock = (z["r"][s, None].astype(np.int64) * 100 + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    h = z["off"][j]
    vals = [
        x[:, :, 5] / 100,
        x[:, :, 7] / 4500,
        x[:, :, 14] > 0,
        near.max(2),
        near.sum(2),
        line.sum(2),
        aim.max(2),
        aim.max(1),
        np.linalg.norm(x[:, :, :3] - z["x"][s, j - 4, :, :3], axis=2) / 120,
    ]
    vals.extend(count(k, h - 32, h, clock).clip(0, 4) for k in ("shot", "step", "give", "take"))
    return np.concatenate([(np.stack(vals, 2) * live[:, :, None])[:, u : u + 5].sum(1) for u in (0, 5)], 1).astype("f")


def tensor(x):
    return torch.as_tensor(x, device="cuda")


def fit(features, path, y, allowed, tr, te):
    n = len(tr)
    torch.manual_seed(297)
    rng = np.random.default_rng(297)
    z = features.astype("f")
    mu = tr.astype(float) @ z / tr.sum(1)[:, None]
    sd = np.sqrt((tr.astype(float) @ (z**2) / tr.sum(1)[:, None] - mu**2).clip(0.01))
    mu, sd = [tensor(v.astype("f"))[:, None] for v in (mu, sd)]
    cases = np.eye(288)[path * 36 + y]
    freq = (tr @ cases).reshape(n, 8, 36)
    smooth = 1 / (1 + T + C) ** 3
    prior = tensor(np.log(freq + 1.5 * smooth[None, None, :]).astype("f"))
    w = torch.nn.Parameter(torch.zeros(n, z.shape[1], 6, device="cuda"))
    avg = torch.zeros_like(w)
    opt = torch.optim.AdamW([w], lr=0.008, weight_decay=2.0, fused=True)
    batch = 128
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (200, batch)) for h in tr]))
    design = tensor(z)
    p = tensor(path.astype(np.int64))
    label = tensor(y.astype(np.int64))
    mask = tensor(allowed)
    basis = tensor(np.stack([T > 0, C > 0, T + C > 1, T > C, C > T, T + C > 0]).astype("f"))
    fold = torch.arange(n, device="cuda")[:, None]
    for k, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        h = ((design[ix] - mu) / sd).clamp(-4, 4)
        branch = p[ix]
        logits = prior[fold, branch] + F.dropout(h, 0.35) @ w @ basis
        logits = logits.masked_fill(~mask[ix, branch], -100)
        loss = F.cross_entropy(logits.flatten(0, 1), label[ix].flatten(), reduction="sum")
        (loss / batch).backward()
        opt.step()
        if k >= 100:
            avg.add_(w.detach() / 100)
    out = np.zeros((len(z), 8, 36), "f")
    with torch.no_grad():
        for lo in range(0, te.sum(1).max(), 128):
            ids = np.stack([np.resize(np.flatnonzero(h), lo + 128)[lo:] for h in te])
            ix = tensor(ids)
            h = ((design[ix] - mu) / sd).clamp(-4, 4)
            logits = prior[:, None] + (h @ avg @ basis)[:, :, None]
            pred = logits.masked_fill(~mask[ix], -100).softmax(-1).cpu().numpy()
            for i, h in enumerate(te):
                take = np.flatnonzero(h)[lo : lo + 128]
                out[take] = pred[i, : len(take)]
    assert np.all(te.sum(0) == 1)
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(MASK) as b, np.load(STEP) as f, np.load(TABLE) as table:
        v = get(f, 32)
        s = v["s"]
        np.testing.assert_array_equal(b["s"], s)
        ix = np.searchsorted(table["s"], s)
        np.testing.assert_array_equal(table["s"][ix], s)
        live = b["live"]
        actual = b["y"][:, :, 0].astype(int)
        t, c = minimum(v["feed"])
        rt = live[:, :5].sum(1)[:, None] - t
        rc = live[:, 5:].sum(1)[:, None] - c
        legal = ~table["illegal"][ix]
        a = rt[:, :, None] - T
        e = rc[:, :, None] - C
        allowed = (a >= 0) & (e >= 0) & ((a + e) > 0)
        # Other losses can precede a terminal gun kill.
        allowed[:, :, 0] = True
        path = v["path"].astype(int)
        i = np.arange(len(s))
        total = actual[:, :5].sum(1) * 6 + actual[:, 5:].sum(1)
        y = total - (6 * t + c)[i, path]
        print("terminal with extra", ((rt[i, path] * rc[i, path] == 0) & (y > 0)).sum())
        assert (y >= 0).all() and allowed[i, path, y].all() and legal[i, path].all()
        print(np.bincount(path[y > 0]), np.bincount(total // 6 + total % 6), flush=True)
        out = dict(s=s, total=total, path=path, extra=y)
        state = np.c_[rt[:, 0], rc[:, 0], z["p"][s] < 5, (z["t"][s] - z["start"][s]) / 6400]
        fresh = design(z, s, 8)
        old = design(z, s, 4)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            probs = project(v[split + "_full"].astype(float), v["feed"])["path"] * legal
            probs /= probs.sum(1, keepdims=True)
            for mode, extra in (("prior", 0 * fresh), ("fresh", fresh), ("old", old), ("roster", 0 * fresh)):
                features = np.c_[state * (mode != "prior"), extra]
                residual = fit(features, path, y, allowed, tr[:, s], te[:, s])
                mix = np.zeros((len(s), 36))
                for h in range(8):
                    j, k = np.where(allowed[:, h] & legal[:, h, None])
                    np.add.at(mix, (j, k + 6 * t[j, h] + c[j, h]), probs[j, h] * residual[j, h, k])
                np.testing.assert_allclose(mix.sum(1), 1, atol=2e-6)
                out[split + "_" + mode] = mix / mix.sum(1, keepdims=True)
                if mode == "fresh":
                    out[split + "_conditional"] = residual
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
