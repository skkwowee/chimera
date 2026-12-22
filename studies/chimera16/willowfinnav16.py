"""Willowfin. Separate navigation from static and movement effects.

Post-hoc controls for the gain over Line. Current restores four current
navigation columns in both directions. Opening adds average and maximum
weighted clearance. Aim also adds alignment. Heading adds directional
weights but omits the joint movement-aim term. Flip swaps toward and
away directions in Heading. Swap moves the last six route columns to
another living teammate, preserving the target. Advance retains only the
focal player's routes, Threat only the opponent's. Both keep all current
columns and the original Ulmus nine-point extrapolation. Pooled messages
can still carry information between those opposite edges. Full, Direct
and Line are the completed Willowfin fits and are never retrained here.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import time

import numpy as np
import pandas as pd
import torch
from gapfresh16 import rotate
from history16 import OUT, development
from willowfinnet16 import BANK, EARLY, FILE, REV, SEEDS, START, K, V, align, fit, inputs, labels, splits, tensor
from willowfinscore16 import bootstrap, first, grade, observed, read

TEST = ("current", "opening", "aim", "heading", "flip", "swap", "advance", "threat")


def path(key):
    return OUT / f"willowfinnav-{key}-local.npz"


def extra(t, b, key):
    x = b["nav"].copy()
    if key in ("current", "opening", "aim", "heading", "flip"):
        x[:, :, dict(current=4, opening=6, aim=7, heading=9, flip=9)[key] :] = 0
    if key == "flip":
        x[:, :, [7, 8]] = x[:, :, [8, 7]]
    if key == "swap":
        other = rotate(t["live"])
        ix = 5 * other[:, V] + K % 5
        x[:, :, 4:] = x[np.arange(len(x))[:, None], ix, 4:]
    y = x[:, REV].copy()
    if key == "advance":
        y[:, :, 4:] = 0
    if key == "threat":
        x[:, :, 4:] = 0
    return tensor(np.concatenate([x, y], -1))


def run(t, b, h, d):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(START) as f:
        u = dict(f)
    split = splits(d, t, "strict")
    x, e, z, live, op = inputs(align(t), u, u["info"], "branch")
    prior = tensor(u["strict"])
    truth = labels(t, b, h)
    for key in TEST:
        now = time.monotonic()
        args = x, torch.cat([e, extra(t, b, key)], -1), z, live, op
        p = torch.stack([fit(args, truth, prior, split, "branch", seed) for seed in SEEDS]).mean(0).cpu().numpy()
        assert np.isfinite(p).all()
        np.savez(path(key), e=t["e"], r=t["r"], pred=p)
        print(key, round(time.monotonic() - now, 2), flush=True)


def score(t, b, h, d):
    y = observed(t, b, h)
    r = t["r"]
    state = {k: grade(t, y, read(t, "strict", k)) for k in ("branch", "line")}
    for k in TEST:
        with np.load(path(k)) as f:
            np.testing.assert_array_equal(t["e"], f["e"])
            p = f["pred"].astype(float)
        q = p[:, :-1].reshape(len(r), 10, 54)
        pred = dict(
            gun=q[:, :, :21],
            hp=q[:, :, 21:42],
            turn=q[:, :, 42:45],
            after=q[:, :, 45:49],
            death=q[:, :, 53],
            win=p[:, -1],
        )
        state[k] = grade(t, y, pred)
    pairs = [(k, "branch") for k in TEST] + [
        ("line", "current"),
        ("current", "opening"),
        ("opening", "aim"),
        ("aim", "heading"),
        ("flip", "heading"),
    ]
    rows = []
    for scope, ix in dict(all=np.arange(len(r)), first=first(r, t["clock"], -np.arange(len(r)))).items():
        stat = bootstrap(d, r[ix])
        for ref, key in pairs:
            for task in ("late", "gun", "later", "trade", "death", "turn"):
                a = state[key]["outside"][task][ix]
                v = state[ref]["outside"][task][ix]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(a),
                        score=a.mean(),
                        base=v.mean(),
                        **stat(v - a),
                    )
                )
                if scope == "all" and task == "late":
                    print(ref, key, a.mean(), v.mean(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "willowfinnav.csv", index=False, float_format="%.9f")


def main():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    for data in (b, h):
        np.testing.assert_array_equal(data["e"], t["e"])
    (score if "--score" in sys.argv else run)(t, b, h, development()[0])


if __name__ == "__main__":
    main()
