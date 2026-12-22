"""Augite. Compare four training lengths on a shared trajectory.

Use Aegirine Plain, average the second half of each prefix and
evaluate without touching the optimizer or the dropout stream.
Generate draws in blocks of 960 across all folds. Verify the
second checkpoint against the prior 960-step forecast. A single
seed alone would not guarantee shared prefixes across folds when
changing the length of an entire block. Development only.
"""

import time
from copy import deepcopy
from hashlib import sha256

import numpy as np
from aegirinegain16 import LONG
from aegirinerace16 import (
    BATCH,
    CACHE,
    SEEDS,
    Race,
    augment,
    bank,
    blocked,
    development,
    extras,
    grid,
    groups,
    loadkit,
    pack,
    read,
    targets,
    tensor,
    torch,
)

FILE = CACHE / "augitescale-paths-local.npz"
MARKS = (480, 960, 1440, 1920)


def batches(tr, seed, n):
    rng = np.random.default_rng(seed)
    order = []
    for start in range(0, n, 960):
        length = min(960, n - start)
        order.append(np.stack([rng.choice(np.flatnonzero(a), (length, BATCH)) for a in tr]))
    return tensor(np.concatenate(order, 1))


def predict(net, x, live, mask, te):
    net.eval()
    length = te.sum(1).max()
    ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
    good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
    p = torch.cat([net(x[h], live[h], mask[h])[0].exp() for h in ix.split(32, 1)], 1)
    return p[good][tensor(np.argsort(np.where(te)[1]))]


def fit(x, live, mask, y, tr, te, seed, marks=MARKS):
    torch.manual_seed(seed)
    net = Race(len(tr), x.shape[-1], "plain")
    draws = batches(tr, seed, max(marks))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    sums = {mark: [torch.zeros_like(p) for p in net.parameters()] for mark in marks}
    out = {}
    for step, h in enumerate(draws.unbind(1), 1):
        opt.zero_grad(set_to_none=True)
        l, _ = net(x[h], live[h], mask[h])
        loss = -(l * y[h]).sum()
        (loss / BATCH).backward()
        opt.step()
        with torch.no_grad():
            for mark, avg in sums.items():
                if step <= mark // 2 or step > mark:
                    continue
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
                if step == mark:
                    clone = deepcopy(net)
                    for a, p in zip(avg, clone.parameters(), strict=True):
                        p.copy_(a / (mark // 2))
                    out[mark] = predict(clone, x, live, mask, te)
    return out


def setup():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    y = targets(z)[0]
    b = bank(z)
    kit = loadkit(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    m = z["dt"] == 16
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    return z, b, kit, y, mask, splits, m, save


def inputs(z, b, kit, key="flat"):
    base = grid(z, b, key, extras(z, b))
    gear = key if key in ("stale", "peer") else "kit"
    return tensor(np.concatenate([base, augment(z, b, gear, kit)], 3))


def check(q, mask):
    p = q[:, :, :21]
    np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
    assert (p[:, :, :20].reshape(-1, 10, 2, 5, 2).sum((2, 4))[~mask] < 1e-6).all()


def run():
    start = time.monotonic()
    z, b, kit, y, mask, splits, m, save = setup()
    x = inputs(z, b, kit)
    actual = pack(y[m])[:, :, :21]
    live = tensor(mask)
    block = tensor(blocked(z, kit, "plain"))
    y = tensor(y)
    digest = sha256()
    with np.load(LONG) as old:
        for k, v in save.items():
            np.testing.assert_array_equal(v, old[k])
        for s, (tr, te) in splits.items():
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            pred = [fit(x, live, block, y, tr, te & m[None], seed) for seed in SEEDS]
            for mark in MARKS:
                v = torch.stack([a[mark] for a in pred]).mean(0).cpu().numpy()
                q = pack(v)
                if mark == 960:
                    np.testing.assert_allclose(q, old[s + "_plain"], atol=1e-6)
                check(q, mask[m])
                digest.update(q.tobytes())
                save[s + "_n" + str(mark)] = q
                print(
                    s,
                    mark,
                    round(time.monotonic() - start, 2),
                    ((q[:, :, :21] - actual) ** 2).sum((1, 2)).mean(),
                    flush=True,
                )
            del pred
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
