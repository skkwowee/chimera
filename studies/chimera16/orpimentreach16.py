"""Orpiment. Add timing of C4 handling and the approach of escorts.

Revisit the GPU race with explicit location and selection flags,
earlier carrier drop estimates and escort movement. Reuse the event
likelihood, training schedule and draws. Keep branch probabilities
to combine with independent conditional round fits in Score. All
held forecasts integrate before scoring and never use actual losses.
Development matches only.
"""

import time
from hashlib import sha256

import numpy as np
from orpimentcargo16 import FILE as CARGO
from orpimentfeatures16 import board
from orpimentfire16 import (
    BATCH,
    OUT,
    SEEDS,
    STEPS,
    Clock,
    decode,
    development,
    groups,
    loss,
    read,
    target,
    tensor,
    torch,
)

FILE = OUT / "orpimentreach-plant-local.npz"


def fit(x, y, truth, cv, k, seed):
    tr, te = cv
    n = len(tr)
    assert not (tr & te).any() and (te.sum(0) == 1).all()
    torch.manual_seed(seed)
    model = Clock(n, x.shape[-1])
    use = tensor(tr.astype("f"))
    use = use / use.sum(1, keepdim=True)
    train = x[torch.arange(len(x), device="cuda"), truth]
    mu = use @ train
    inv = ((use @ train.square() - mu.square()).clamp_min(0.025**2)).rsqrt()

    def normalize(a):
        return ((a - mu[:, None]) * inv[:, None]).clamp(-4, 4)

    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss(model(normalize(train[h])), y[h], k).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, p in zip(avg, model.parameters(), strict=True):
                    v.add_(p)
    model.eval()
    with torch.no_grad():
        for v, p in zip(avg, model.parameters(), strict=True):
            p.copy_(v / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        result = []
        for h in ix.split(32, 1):
            raw = model(normalize(x[h].flatten(1, 2))).unflatten(1, (h.shape[1], 16))
            values = decode(raw, k)
            result.append(torch.cat([values[..., :6], values[..., 27:]], -1))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    y = target(z)
    truth = tensor(z["truth"])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {k: z[k] for k in ("r", "tick")}
    raw = board(z, "race")
    with np.load(CARGO) as f:
        for a in save:
            np.testing.assert_array_equal(f[a], save[a])
        for k in ("full", "direct", "rotate", "reverse", "shift", "state", "lag", "fixed"):
            u = f[k if k in ("rotate", "reverse", "shift", "lag", "fixed") else "full"].copy()
            if k == "state":
                u[:, :, int(f["state"]) :] = 0
            x = tensor(np.concatenate([raw, u], 2))
            for s, cv in splits.items():
                if k not in ("full", "direct") and s != "strict":
                    continue
                start = time.monotonic()
                q = torch.stack([fit(x, y, truth, cv, k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
                assert q.shape == (len(x), 16, 8) and np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
                np.testing.assert_allclose(q[:, :, :5].sum(2), 1, atol=2e-6)
                digest.update(q.tobytes())
                p = (q * z[s][:, :, None]).sum(1)
                plant = q[:, :, 6 if k == "direct" else 0]
                save[s + "_" + k] = p
                save[s + "_" + k + "_plant"] = plant
                pred = (plant * z[s]).sum(1)
                err = ((pred - (z["case"] == 0)) ** 2).mean()
                print(s, k, round(time.monotonic() - start, 2), round(err, 7), flush=True)
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
