"""Tantalite. How far ahead can the casualty model help?

Exploratory refits after the five-second test. Change both the future
loss set and conditional win prices. Keep Wide, seeds and splits fixed.
Report loss counts, personal risks and conditional round estimates.
These are independently trained horizons, so cumulative forecasts can
cross. No observed outcome is passed to a held prediction. Development.
"""

import time
from hashlib import sha256

import numpy as np
from tantalitebank16 import OUT, development, read
from tantaliteprice16 import BITS, IDS, context, labels, logistic, standard, values
from tantaliteset16 import SEEDS, collapse, design, features, fit, groups, tensor, torch

FILE = OUT / "tantalitehorizon-length-local.npz"
HORIZONS = (2, 3, 8, 12)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    a = {k: v[hold] for k, v in z.items()}
    save = {k: a[k] for k in ("r", "tick")}
    state, body, danger = context(a, d)
    count, slot = values(a, body, danger)
    digest = sha256()
    x = design({k: tensor(v) for k, v in features(z)}, "joint")
    live = tensor(z["live"])
    for duration in HORIZONS:
        idx, _ = labels(z, duration * 64)
        truth = tensor(idx)
        actual = count[np.arange(len(state)), IDS[idx[hold]]]
        who = (slot * BITS[idx[hold], :, None]).sum(1)
        for s, (train, take) in splits.items():
            start = time.monotonic()
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (train & te).any()
            q = torch.stack([fit(x, live, truth, train, te, "joint", seed) for seed in SEEDS]).mean(0)
            digest.update(q.cpu().numpy().tobytes())
            n = len(state)
            p = dict(offset=np.zeros((n, 36)), slot=np.zeros((n, 10)), count=np.zeros((n, 36)))
            for tr, test in zip(train[:, hold], te[:, hold], strict=True):
                u = standard(state, tr)
                u[:, 26:] *= 0.5
                y = a["win"][tr]
                beta = logistic(np.c_[u[tr], actual[tr], who[tr]], y, penalty=125)
                p["offset"][test] = (u[test] @ beta[:-9])[:, None] + count[test] @ beta[-9:-4]
                p["slot"][test] = slot[test] @ beta[-4:]
                v = logistic(np.c_[u[tr], actual[tr]], y, penalty=125)
                p["count"][test] = (u[test] @ v[:-5])[:, None] + count[test] @ v[-5:]
            torch.backends.cuda.matmul.allow_tf32 = False
            out = collapse(q, p)
            torch.backends.cuda.matmul.allow_tf32 = True
            np.testing.assert_allclose(out[:, :36].sum(1), 1, atol=2.0e-6)
            assert np.isfinite(out).all()
            save[s + "_h" + str(duration)] = out
            print(s, duration, round(time.monotonic() - start, 2), np.mean((out[:, 71] - a["win"]) ** 2), flush=True)
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
