"""Ulmus. Remove every shared-player demo and refit the full pipeline.

Carry over every regular and injury training exclusion from the strict
split. In addition remove any demo with a player from the held demo,
including stand-ins. Apply the same exclusions to the conditional
win model, normalization and CUDA training. Only open +16 clocks are
scored here. No player identities as model inputs. Pair counts only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import time

import numpy as np
import torch
from history16 import OUT
from tupelovalue16 import setup
from ulmusnet16 import BANK, EARLY, SEEDS, fit, folds, inputs, labels, tensor
from ulmusprior16 import build
from ulmusvalue16 import CACHE

CLEAN = OUT / "ulmusclean-local.npz"
MODELS = ("graph", "still", "count", "peer")


def path(key):
    return OUT / f"ulmuscheck-{key}-local.npz"


def prepare():
    z = setup()
    with np.load(CACHE) as f:
        for k in ("overlap", "codes"):
            z[k] = f[k]
        np.testing.assert_array_equal(f["r"], z["r"])
    prior = build(z, "strict", True)
    ids = z["codes"][z["r"]]
    tr, te = folds(z["d"], z["r"], "strict")
    for i in range(len(tr)):
        held = np.unique(ids[te[i]])
        assert len(held) == 1
        tr[i] &= z["overlap"][held].max(0)[ids] == 0
        assert not z["overlap"][np.ix_(held, np.unique(ids[tr[i]]))].any()
    fields = dict(e=z["t"]["e"], tr=tr & z["ready"], te=te, info=z["info"].astype("f"), prior=prior)
    if CLEAN.exists():
        with np.load(CLEAN) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(CLEAN, **fields)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    from salalbank16 import FILE

    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    with np.load(CLEAN) as f:
        b = dict(f)
    for data in (u, h, b):
        np.testing.assert_array_equal(data["e"], t["e"])
    ready = t["alive"][:, :, 2].any(1)
    target = labels(t, u, h)
    split = b["tr"], b["te"]
    prior = tensor(b["prior"])
    with np.load(OUT / "ulmusvalue-strict-local.npz") as f:
        bench = f["clean_context"]
    for key in MODELS:
        ts = time.monotonic()
        args = inputs(t, u, b["info"], key)
        p = torch.stack([fit(args, target, prior, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
        np.testing.assert_allclose(p[ready, 14], bench[ready], atol=2.0e-6)
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=2e-6)
        p[~ready] = 0
        np.savez(path(key), r=t["r"], e=t["e"], pred=p)
        print(key, round(time.monotonic() - ts, 2), flush=True)


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        main()
