"""Average winner forecasts over predicted combat path, plant and site.
Actual site selects training examples only. Both sites are evaluated
on each test board, then weighted with fold-held destination forecasts.
"""

import numpy as np
from crocoitecoralchoice16 import FILE as CHOICE
from crocoitejasperprice16 import PRIOR, ROOT, ROUTE, development, fields, g, inputs, sample, solve, torch, units

FILE = ROOT / "crocoitecoraljoint-local.npz"


def access(f, mode):
    live = f["live"]
    route = f["dist"][:, :, :, 0]
    near = np.exp(-route[:, 10:20] / 850) * live[:, :, None]
    speed = ((route[:, :10] - route[:, 10:20]) / 110).clip(-1, 1)
    if mode == "still":
        speed *= 0
    drive = near * speed
    cols = []
    for j in (0, 5):
        a = near[:, j : j + 5]
        v = drive[:, j : j + 5]
        cols.extend([a.sum(1), a.max(1), (a**2).sum(1), v.sum(1), v.max(1)])
    return np.stack(cols, 2)


def run(x, extra, h, y, site, path, tr, te, mass, terminal, qs):
    n = len(site)
    answer = {name: np.zeros(n) for name in ["plain", "mixed", *qs]}
    x = units(x)
    win = units(y[:, 1])[None, :, None]
    plant = units(y[:, 0])[None, :, None]
    observed = units(extra[np.arange(n), path])
    chosen = units(h[np.arange(n), site.clip(0, 1)])
    for lo in range(0, len(tr), 10):
        idx, j = np.where(te[lo : lo + 10])
        if not len(j):
            continue
        w = units(tr[lo : lo + 10])[:, :, None]

        def scale(x, w):
            mu = w.transpose(1, 2) @ x / w.sum(1, keepdim=True)
            sd = (((x - mu) ** 2 * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)).sqrt().clamp_min(0.025)
            return mu, sd

        mu, sd = scale(x, w)
        z = torch.cat([torch.ones_like(w), ((x - mu) / sd).clamp(-5, 5)], 2)
        a = torch.cat([z, observed.expand(len(w), -1, -1)], 2)
        mu, sd = scale(chosen, w * plant)
        aug = torch.cat([a, ((chosen - mu) / sd).clamp(-5, 5)], 2)
        base = z[idx, j, None, :].expand(-1, extra.shape[1], -1)
        test = torch.cat([base, units(extra[j])], 2)

        def predict(target, weight, a=a, test=test, idx=idx):
            return (test @ solve(a, target, weight, 120)[idx]).sigmoid().squeeze(2).cpu().numpy()

        def average(p, j=j):
            return (np.where(terminal[j] >= 0, terminal[j], p) * mass[j]).sum(1)

        answer["plain"][j] = average(predict(win, w))
        p = predict(plant, w)
        no = (1 - p) * predict(win, w * (1 - plant))
        answer["mixed"][j] = average(no + p * predict(win, w * plant))
        beta = solve(aug, win, w * plant, 120)[idx]
        pred = []
        for side in (0, 1):
            add = ((units(h[j, side])[:, None] - mu[idx]) / sd[idx]).clamp(-5, 5)
            t = torch.cat([test, add.expand(-1, test.shape[1], -1)], 2)
            pred.append((t @ beta).sigmoid().squeeze(2).cpu().numpy())
        for name, q in qs.items():
            answer[name][j] = average(no + p * (pred[0] + (pred[1] - pred[0]) * q[j, None]))
    return answer


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(CHOICE) as a, np.load(PRIOR) as b:
        s = f["s"]
        for bank in (a, b):
            np.testing.assert_array_equal(s, bank["s"])
        delta, terminal = fields(f)
        out = dict(s=s)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            qs = {k: a[key + k] for k in ("full", "solo", "attack", "wrong")}
            qs.update(equal=np.full(len(s), 0.5), opposite=1 - qs["full"])
            for mode in ("still", "race"):
                v = inputs(z, f, mode)
                u = v[:, :28].reshape(len(v), 2, 14)
                x = np.c_[f["state"], u.sum(1), abs(u[:, 0] - u[:, 1]), v[:, 28:]]
                result = run(
                    x,
                    delta,
                    access(f, mode),
                    f["y"][:, 3:],
                    a["site"],
                    f["path"],
                    tr[:, s],
                    te[:, s],
                    b[split],
                    terminal,
                    qs,
                )
                for name, p in result.items():
                    out[key + mode + name] = p
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
