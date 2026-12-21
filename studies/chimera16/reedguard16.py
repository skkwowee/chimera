"""Add potential supporting fire and cue timing to the Reed GPU study.

Joint and direct-only share one set of inputs. For each split blank
retains the same parameter width with all new channels zero. Other
controls alter the new features alone. A peer has another teammate's
response, wrong mismatches the opponent a helper covers. Equal averages
the response across surviving players of each side. All development.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse

import numpy as np
import torch
from reedcover16 import FILE
from reednet16 import SPLITS, inputs, run

MAIN = ("guard", "blank", "pure")
TEST = ("reverse", "mismatch", "peer", "stale", "equal", "mute", "alone")


def design(z, b, key):
    live = z["live"]
    cover = b[{"reverse": "reverse", "mismatch": "wrong"}.get(key, "cover")]
    acts = b[{"stale": "lag", "peer": "peer"}.get(key, "action")]
    if key == "equal":
        m = acts.reshape(len(live), 2, 5, -1).sum(2) / live.reshape(-1, 2, 5).sum(2)[:, :, None]
        acts = np.repeat(m, 5, axis=1).astype("f") * live[:, :, None]
    if key == "alone":
        cover = cover.copy()
        cover[:, :, 4:] = 0
    extra = np.concatenate([b["priority"], cover, acts * (key != "mute")], 2) * (key != "blank")
    return dict(z, base=np.concatenate([z["base"], extra], 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--model", choices=MAIN + TEST)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, a = inputs()
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(z["r"], b["r"])
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            run(design(z, b, key), a, split, key)


if __name__ == "__main__":
    main()
