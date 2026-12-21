"""Will players reach a contested site before they lose the angle?

Predict 29 fighting states, seven site states and the 15s outcome
jointly with Reed's architecture. For each of ten players use Umber's
opportunities for firing or being hit on a nearby displacement, Vale's
possible counterfire and pressure on each site. Include the access
unique to each player over the second-closest living teammate.
All inputs stop at the pause. Angles use spectator information and
do not establish awareness. Development recordings only.

Joint uses both blocks and eight supervision targets. Pure has the
same inputs and only the terminal loss. Blank keeps equal width.
Angle and access isolate blocks, peer changes opening assignments,
rotate moves only the site block between living teammates, stale
shifts the site change back one second. Reverse flips displacement
alignment. Quiet removes earlier Oak and Pine cue blocks, while
swap rotates only these two blocks. Round changes training weights.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import SEEDS, tensor
from gapfresh16 import rotate
from history16 import OUT
from oaknet16 import SPLITS, setup
from reedguard16 import FILE
from reedguard16 import design as enrich
from reednet16 import design, one
from reednet16 import inputs as source
from shoalgrid16 import REV

MAIN = ("joint", "blank", "pure")
TEST = ("angle", "access", "peer", "rotate", "stale", "reverse", "quiet", "swap", "round")


def path(split, key):
    return OUT / f"wakenet-{split}-{key}-local.npz"


def access(z, dist, age=0):
    live = z["live"]
    n = len(live)
    order = np.c_[z["focus"], 1 - z["focus"]]
    d = dist[np.arange(n)[:, None], order]

    def values(k):
        raw = np.exp(-d[:, :, k] / 850) * live[:, None]
        a = raw.reshape(n, 2, 2, 5)
        top = np.partition(a, -2, axis=-1)
        excess = (a - top[..., -2, None]).clip(min=0)
        return np.concatenate([raw, excess.reshape(raw.shape)], 1).transpose(0, 2, 1)

    v = values(-1)
    rate = values(-1 - age) - values(-3 - age)
    return np.concatenate([v, rate, rate * v, rate * (v > 0.45)], 2).astype("f")


def inputs():
    z, a = source()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        z = enrich(z, dict(f), "guard")
    with np.load(OUT / "radargrid-local.npz") as f:
        np.testing.assert_array_equal(f["lags"], [128, 96, 64, 32, 0])
        dist = f["dist"][z["r"], :, :, :, 0]
    live = z["live"]
    b = dict(site=access(z, dist), old=access(z, dist, 2), peer=rotate(live), raw=dist)

    def read(name):
        with np.load(OUT / f"{name}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], z["r"])
            np.testing.assert_array_equal(f["valid"].reshape(-1, 10, 5).any(2), live)
            return f["probe"]

    p = read("umberline")
    cover = read("valeline")

    def channels(speed):
        # Orientation of p is I moving, J holding. Reverse that assignment
        # to include stationary I looking at a moving opponent as well.
        x = np.concatenate([p[:, :, [3, 4, 5, 6, 9, 10, 11, speed]], cover[:, :, [1, 2, 3, 6, 10, 11]]], 2)
        both = np.concatenate([x, x[:, REV]], 2).reshape(len(x), 10, 5, -1)
        out = np.concatenate([both.max(2), both.mean(2)], 2)
        assert not out[~live].any()
        return out.astype("f")

    b.update(angle=channels(12), reverse=channels(13))
    return z, a, b


def features(z, b, key):
    row = np.arange(len(z["live"]))[:, None]
    angle = b["reverse" if key == "reverse" else "angle"]
    site = b["old" if key == "stale" else "site"]
    if key == "peer":
        angle = angle[row, b["peer"]]
    if key == "rotate":
        site = site[row, b["peer"]]
    v = np.concatenate([angle * (key not in ("blank", "access")), site * (key not in ("blank", "angle"))], 2)
    v *= z["live"][:, :, None]
    assert np.isfinite(v).all()
    return dict(z, base=np.concatenate([z["base"], v], 2))


def run(z, a, split, key, output=path, learn=one):
    start = time.monotonic()
    prep = setup(design(z, a, key), key, split)
    prep[2]["possible"] = tensor(a["possible"])
    if key != "coarse":
        prep[3]["fight"] = tensor(z["code"])
    mask = prep[1].any(0)
    runs = [learn(prep, key, seed) for seed in SEEDS]
    out = {k: np.stack([u[k] for u in runs]).mean(0) for k in runs[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        if k != "actor":
            np.testing.assert_allclose(v.sum(-1) if k == "byfight" else v.reshape(len(v), -1).sum(1), 1.0, atol=1e-6)
    if key != "pure":
        np.testing.assert_allclose(out["chain"].sum(2), out["site"], atol=1e-6)
        if key != "coarse":
            assert not out["fight"][~a["possible"][mask]].any()
        assert not out["actor"][~z["live"][mask]].any()
    np.savez(output(split, key), r=z["r"][mask], **out)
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
    z, a, b = inputs()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            run(features(z, b, key), a, split, key)
