"""Hemimorphite. Match the longer survival fit on all three refits.

All development wounds, supervised at impact and where eligible at
+8 and +16. Fixed endpoint tick +128. First reproduce Scorodite's
longer tree and train its direct competitor for as many steps with
identical draws. Then test the same heads averaging weights over the
second half of training. The primary survival comparison is the
+16 long tree vs long direct. Restrict action and timing controls to
the averaged network. Only prefixes enter inference. No live use.
"""

import time
from hashlib import sha256

import numpy as np
from scoroditelean16 import FILE as LAST
from scoroditelean16 import (
    OUT,
    SEEDS,
    Compact,
    decode,
    development,
    groups,
    objective,
    read,
    state,
    target,
    tensor,
    torch,
)
from tanzanitenet16 import BATCH, STEPS, fit, scale

FILE = OUT / "hemimorphitefire-replay-local.npz"
MAIN = ("long", "direct", "average", "single", "event")
TEST = ("wrong", "static", "solo", "back", "stale", "price", "early", "older")


def smooth(args, split, k, seed):
    x, e, y = args
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    m, s = scale(x, tr)
    model = Compact(n, x.shape[-1], e.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.25, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(h), (2 * STEPS, BATCH)) for h in tr]))

    def run(h):
        return model(((x[h] - m) * s).clamp(-4, 4), None)

    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draw.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = objective(run(h), y[h], "direct" if k == "single" else "long")
        loss.backward()
        opt.step()
        if step >= STEPS:
            with torch.no_grad():
                for v, p in zip(avg, model.parameters(), strict=True):
                    v.add_(p)
    model.eval()
    with torch.no_grad():
        for v, p in zip(avg, model.parameters(), strict=True):
            p.copy_(v / STEPS)
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        pred = torch.cat([decode(run(j)) for j in ix.split(96, 1)], 1)
        return pred[good][tensor(np.argsort(np.where(te)[1]))]


def forecast(args, cv, k, seed):
    if k in ("long", "direct"):

        def loss(q, y, _):
            return objective(q, y, k)

        return fit(args, cv, "long", seed, Compact, loss, decode)
    return smooth(args, cv, k, seed)


def design(z, k):
    x, e = state(z, k)
    if k in ("early", "older", "price"):
        # Retain current health, gear and shot information. Freeze
        # only the helper block or the movement/cover block at impact.
        old = x[tensor(z["idx"])]
        if k == "early":
            x[..., 31:39] = old[..., 31:39]
        elif k == "older":
            x[..., 26:31] = old[..., 26:31]
            x[..., 39:45] = old[..., 39:45]
        else:
            x[..., 31:39] = 0
            x[..., 26:31] = 0
            x[..., 39:45] = 0
    return x, e


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    label = target(z)
    y = tensor(label)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {a: z[a] for a in ["r", "tick", "age", "idx"]}
    for k in MAIN + TEST:
        args = (*design(z, k), y)
        for s, cv in splits.items():
            if k in TEST and s != "strict":
                continue
            assert not (cv[0] & cv[1]).any() and (cv[1].sum(0) == 1).all()
            start = time.monotonic()
            q = torch.stack([forecast(args, cv, k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            for j in [0, 4]:
                np.testing.assert_allclose(q[:, j : j + 4].sum(1), 1, atol=1e-6)
            digest.update(q.tobytes())
            j = 4 if k in ("direct", "single") else 0
            score = ((q[:, j : j + 4] - label[:, 17:21]) ** 2).sum(1)
            print(
                s,
                k,
                round(time.monotonic() - start, 2),
                torch.cuda.max_memory_allocated() // 2**20,
                [round(float(score[z["age"] == a].mean()), 6) for a in [0, 8, 16]],
                flush=True,
            )
            save[s + "_" + k] = np.rint(q * 65535).astype("u2")
            if k == "long" and s == "strict":
                with np.load(LAST) as f:
                    np.testing.assert_array_equal(f["strict_long"], save["strict_long"])
    np.savez_compressed(FILE, digest=digest.hexdigest(), **save)
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
