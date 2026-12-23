"""Integrate over every casualty subset under fixed independent risks.
Only training outcomes enter the conditional cost regression."""

import numpy as np
from crocoitecontestvalue16 import context, integrate, m
from crocoitecostnet16 import FILE as NET
from crocoitecostnet16 import ROOT, rotate, torch
from crocoitecosttrade16 import EDGE, TEN, development, earliest, g, sample
from crocoiteescrowvalue16 import distribution

FILE = ROOT / "crocoitecostvalue-subsets-local.npz"
SIGN = np.where(np.arange(10) < 5, -1.0, 1.0)


def gpu(a):
    return torch.as_tensor(a, dtype=torch.float64, device="cuda")


def integrate_subsets(risk):
    bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)
    mask = gpu(bits.T)
    prob = gpu(risk)
    mass = torch.ones((len(prob), 1024), device="cuda", dtype=torch.float64)
    for i in range(10):
        mass *= torch.where(mask[i] > 0, prob[:, i, None], 1 - prob[:, i, None])
    torch.testing.assert_close(mass.sum(1), torch.ones_like(prob[:, 0]))

    def predict(base, cost):
        return (mass * (gpu(base[:, None]) + gpu(cost) @ mask).sigmoid()).sum(1).cpu().numpy()

    return predict


def fit(x, win, cv, dead, desc):
    base = np.zeros(len(x))
    shift = np.zeros(len(x))
    contribution = np.zeros_like(desc)
    for tr, te in zip(*cv, strict=True):
        xx, st = m.transform(x, tr)
        train = np.einsum("ij,ijk->ik", dead[tr] * SIGN, desc[tr])
        beta = m.logistic(np.c_[xx, 4 * (dead[tr] @ SIGN), train], win[tr], penalty=120)
        base[te] = st(x[te]) @ beta[: xx.shape[1]]
        shift[te] = 4 * beta[xx.shape[1]]
        contribution[te] = desc[te] * beta[xx.shape[1] + 1 :]
    return base, shift[:, None] * SIGN, contribution * SIGN[None, :, None]


def centered(a, live):
    x = a.astype(float).reshape(len(live), 2, 5, -1)
    mask = live.reshape(len(live), 2, 5, 1)
    x = (x - (x * mask).sum(2, keepdims=True) / mask.sum(2, keepdims=True)) * mask
    return x.reshape(len(live), 10, -1)


def riskbank(b, e, split):
    q, w, live, view, i, j = [b[k] for k in ("q", "w", "live", "view", "i", "j")]
    slot = b[split + "_full"][:, 0]
    a = e[split + "_full"]
    ix = e["ix"]
    lookup = np.full(live.shape, -1)
    lookup[q, w] = np.arange(len(q))
    rev = lookup[q[ix], e["p"]]
    assert (rev >= 0).all()

    def pool(idx, v):
        return np.bincount(idx, weights=v, minlength=len(q)).clip(0, 1)

    pair = (pool(ix, a[:, 8]) + pool(rev, a[:, 7])) / 2
    hidden = (w != i[q]) & (w != j[q]) & ~view[q, w].any(1)
    out = np.zeros(live.shape)
    out[q, w] = np.where(hidden, pair, slot)
    return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    with np.load(TEN) as b, np.load(NET) as n, np.load(EDGE) as e:
        s, i, j, q, w, live, view = [b[k] for k in ("s", "i", "j", "q", "w", "live", "view")]
        h = np.full_like(s, 32)
        first = earliest(z, s, h, i, j, s >= 0)
        x, pressure, win, _ = context(z, d, s, h, j)
        dead = np.zeros(live.shape)
        dead[q, w] = b["y"][:, 0]
        np.testing.assert_array_equal(s[q], n["s"])
        hidden = live & ~view.any(2) & (np.arange(10) != i[:, None]) & (np.arange(10) != j[:, None])
        bank = dict(s=s, first=first, win=win, live=live, dead=dead, hidden=hidden)
        r = np.arange(len(s))[:, None]
        perm = rotate(live)
        screen = rotate(hidden)
        a = centered(n["full"], live)
        features = dict(
            health=a[:, :, 2:3],
            gear=a[:, :, 2:4],
            distance=a[:, :, :2],
            cover=a[:, :, [4, 6, 8, 10]],
            aim=a[:, :, 12:],
            full=a,
            static=centered(n["static"], live),
            wrong=centered(n["wrong"], live),
            reverse=centered(n["reverse"], live),
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            risk = riskbank(b, e, split)
            predict = integrate_subsets(risk)
            direct, table = integrate(pressure, win, cv, dead @ SIGN + 5, 11)
            count = (table * distribution(risk)).sum(1)
            out = dict(count=count, direct=direct)
            for name, feat in features.items():
                base, delta, cost = fit(pressure, win, cv, dead, feat)
                inc = cost.sum(2)
                out[name] = predict(base, delta + inc)
                if name in ("cover", "full", "gear"):
                    out[name + "_swap"] = predict(base, delta + inc[r, perm])
                    out[name + "_screen"] = predict(base, delta + inc[r, screen])
                    out[name + "_zero"] = predict(base, delta)
                if name == "full":
                    cover = cost[:, :, 4:12].sum(2)
                    out["linkswap"] = predict(base, delta + inc - cover + cover[r, perm])
                    out["linkscreen"] = predict(base, delta + inc - cover + cover[r, screen])
            base, delta, _ = fit(pressure, win, cv, dead, a[:, :, :0])
            np.testing.assert_allclose(count, predict(base, delta), atol=1e-8)
            bank.update({split + "_" + k: v for k, v in out.items()})
            print(split, len(out), flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
