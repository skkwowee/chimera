"""Forecast joint pressure and engagement using eight-Hz histories.

Pine keeps its original route differences, loadouts and cue response.
Add physical geometry and a short personal history of C4, zone and
input buttons. Main auxiliaries are site presence, death, candidate
input and early release. Classic restores opener and trade auxiliaries.
Controls affect only additional geometry and inputs. History and geo
move their respective blocks back one second. Peer and displaced cycle
them among living teammates. Off removes input additions, pathless
removes geometry additions. Direct training uses the same actor inputs.
Development only. Five seconds at 64 ticks/s, sampled every eight ticks.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import SEEDS
from gapfresh16 import rotate
from history16 import OUT
from oaknet16 import SPLITS, one, setup
from pinenet16 import design as base
from pinenet16 import inputs as pine
from quaygrid16 import FILE

MAIN = ("joint", "round", "pure")
TEST = ("classic", "history", "peer", "geo", "displaced", "off", "pathless", "no_buttons")


def path(split, key):
    return OUT / f"quaynet-{split}-{key}-local.npz"


def inputs():
    z, a = pine()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        a["past"] = f["x"]
        a["prior_buttons"] = f["lag"]
        aux = z["aux"].copy()
        aux[:, :, 2] = f["candidate"]
        aux[:, :, 3] = f["released"][:, None] & (np.arange(10) == f["who"][:, None])
        assert (aux[:, :, 3] <= aux[:, :, 2]).all()
        a["aux"] = aux
    with np.load(OUT / "quayroute-local.npz") as f:
        for k in ("r", "focus", "live"):
            np.testing.assert_array_equal(z[k], f[k])
        a["geo"] = f["x"]
        a["prior_geo"] = f["lag"]
    return z, a


def design(z, a, key):
    v = base(z, a, "raw")
    live = z["live"]
    h = a["prior_buttons" if key == "history" else "past"].copy()
    g = a["prior_geo" if key == "geo" else "geo"]
    if key == "no_buttons":
        h[:, :, [*range(3, 9), *range(12, 19)]] = 0

    def swap(m):
        return m[np.arange(len(live))[:, None], rotate(live)]

    if key == "peer":
        h = swap(h)
    if key == "displaced":
        g = swap(g)
    extra = np.concatenate([h * (key != "off"), g * (key != "pathless")], 2) * live[:, :, None]
    v["base"] = np.concatenate([v["base"], extra.astype("f")], 2)
    if key != "classic":
        v["aux"] = a["aux"]
    return v


def run(z, a, split, key):
    start = time.monotonic()
    prep = setup(design(z, a, key), key, split)
    mask = prep[1].any(0)
    runs = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.stack([u[k] for u in runs]).mean(0) for k in runs[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        if k != "actor":
            np.testing.assert_allclose(v.sum(-1) if k == "byfight" else v.reshape(len(v), -1).sum(1), 1.0, atol=1e-6)
    if key != "pure":
        np.testing.assert_allclose(out["chain"].sum(2), out["cross"].sum(1), atol=1e-6)
        assert not out["actor"][~z["live"][mask]].any()
    np.savez(path(split, key), r=z["r"][mask], **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, a = inputs()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            run(z, a, split, key)
