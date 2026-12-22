"""Augite. Backpropagate a round objective through ten injuries.

Use fixed training-fold round prices. In the additional training
loss only, approximate the value of a joint outcome with the
no-injury price plus the sum of each player's individual price
change. Do not clip this approximation in the training gradient.
Outcome uses the actual round winner as target. Teacher uses the
same approximation on the realized injury labels. Strong increases
the weight on the winner. Score held rounds with the original
36-outcome distribution, not the approximation. Use no observed
held outcomes to produce predictions. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from augiteprice16 import SAVE, branches, choose_rows, design, expit, injury, label, logistic, standard
from augitescale16 import (
    BATCH,
    CACHE,
    SEEDS,
    Race,
    batches,
    check,
    development,
    inputs,
    pack,
    predict,
    setup,
    tensor,
    torch,
)

FILE = CACHE / "augiteutility-paths-local.npz"
MAIN = {"outcome": 4.0, "teacher": 4.0}
EXTRA = {"strong": 20.0}
STEPS = 960


def prices(z, x, basis, obs, select, tr, te, m, old):
    rows = []
    ind = np.array([0, 6, 12, 18, 1, 2, 3])
    pos = m.cumsum() - 1
    sample = basis[:, ind]
    for a, b in zip(tr, te, strict=True):
        use = np.flatnonzero(a & select)
        g = standard(x, use)
        fit = logistic(np.c_[g[use], obs[use]], z["win"][use], penalty=100)
        rates = expit((g @ fit[: g.shape[1]])[:, None] + sample @ fit[g.shape[1] :])
        h = b & m
        np.testing.assert_allclose(rates[h], old[pos[h]][:, ind], atol=1e-7)
        rates[:, 1:] -= rates[:, :1]
        rows.append(rates.astype("f"))
    return tensor(np.stack(rows))


def value(p, c):
    u = p[..., :10].reshape(*p.shape[:2], 2, 5, 5, 2).sum((3, 4))
    d = p[..., 10:60].reshape(*p.shape[:2], 2, 5, 50).sum((3, 4))
    change = torch.cat([u, d[..., None]], 3).flatten(2)
    return c[..., 0] + (c[..., 1:] * change).sum(2)


def fit(x, live, y, win, cost, tr, te, seed, key, weight):
    torch.manual_seed(seed)
    net = Race(len(tr), x.shape[-1], "plain")
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    row = torch.arange(len(tr), device="cuda")[:, None]
    for step, h in enumerate(batches(tr, seed, STEPS).unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, _ = net(x[h], live[h], live[h].unsqueeze(-1))
        coef = cost[row, h]
        target = value(y[h], coef) if key == "teacher" else win[h]
        loss = -(l * y[h]).sum() + weight * (value(l.exp(), coef) - target).square().sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
    with torch.no_grad():
        for a, p in zip(avg, net.parameters(), strict=True):
            p.copy_(a / (STEPS // 2))
        return predict(net, x, live, live.unsqueeze(-1), te)


def run():
    start = time.monotonic()
    z, b, kit, y, mask, splits, m, save = setup()
    x = inputs(z, b, kit)
    actual = pack(y[m])[:, :, :21]
    y = tensor(y)
    win = tensor(z["win"].astype("f"))
    live = tensor(mask)
    state = design(z, development()[0])[0]
    basis = branches(z, True)
    idx = label(z, *injury(z)[:2])[0]
    obs = basis[np.arange(len(idx)), idx]
    select = choose_rows(z)
    digest = sha256()
    with np.load(SAVE) as old:
        for k, v in save.items():
            np.testing.assert_array_equal(v, old[k])
        for s, (tr, te) in splits.items():
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            cost = prices(z, state, basis, obs, select, tr, te, m, old[s + "_base_rates"])
            for key, weight in (MAIN | EXTRA).items():
                if s != "strict" and key in EXTRA:
                    continue
                v = (
                    torch.stack([fit(x, live, y, win, cost, tr, te & m[None], seed, key, weight) for seed in SEEDS])
                    .mean(0)
                    .cpu()
                    .numpy()
                )
                q = pack(v)
                check(q, mask[m])
                save[s + "_" + key] = q
                digest.update(q.tobytes())
                print(
                    s,
                    key,
                    round(time.monotonic() - start, 2),
                    ((q[:, :, :21] - actual) ** 2).sum((1, 2)).mean(),
                    flush=True,
                )
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
