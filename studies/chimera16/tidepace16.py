"""Can teammate arrivals covary even when every personal probability is fixed?

Mix independent presence with a shared uniform threshold for each side.
On a shared draw, every survivor with a probability above it is present.
Separate draws per team. Sorted probabilities give the exact count law
for each survivor subset. Compare team strengths, shared subgroups and
rotated subgroup memberships. No weights estimated from held targets.
A convenient latent dependence model cannot establish coordination.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development
from strandfit16 import SPLITS
from tideroster16 import CONTROL, DIRECTION, LOSS, STACK, L, R, joint, table
from tideroster16 import path as roster
from tidezone16 import path as individual


def path(s):
    return OUT / f"tidepace-{s}-local.npz"


def common(x):
    # Survival function of occupied count on a common threshold.
    sorted_ = np.sort(x[:, None, :] * (1 - LOSS[None]), axis=-1)[:, :, ::-1]
    return -np.diff(sorted_, axis=2, prepend=1.0, append=0.0)


def divided(x, group):
    # Different uniforms for the two subgroups.
    a = common(x * group)
    b = common(x * ~group)
    p = np.zeros_like(a)
    for j in range(6):
        p[:, :, j:] += a[:, :, j, None] * b[:, :, : 6 - j]
    np.testing.assert_allclose(p.sum(2), 1, atol=1e-9)
    return p


def build(s):
    g, t = data()
    with np.load(individual(s)) as f:
        r = f["r"]
        prob = f["full"]
    ix = np.searchsorted(g["r"], r)
    with np.load(roster(s)) as f:
        np.testing.assert_array_equal(r, f["r"])
        base = f["full"]
        mild = f["team"]
        y = f["y"]
    prior = np.load(OUT / f"braidrate-{s}-pressure-local.npy", mmap_mode="r")
    out = dict(base=base, mild=mild)
    store = np.empty((len(r), 36, 36), dtype="f")
    h = development()[1][r, -1]
    for j in range(0, len(r), 640):
        sl = slice(j, j + 640)
        x = prob[sl]
        m = prior[sl].reshape(-1, 32, 32).transpose(0, 2, 1)
        row = ix[sl]
        loc = h[sl, :, :3].reshape(-1, 2, 5, 3)
        dist = np.linalg.norm(loc[:, :, :, None] - loc[:, :, None, :], axis=-1)
        live = g["live"][row].reshape(-1, 2, 5)
        peer = g["peer"][row]
        # Group players nearest to one of the two most separated teammates.
        # A singleton goes into group zero. The complement has no mass.
        pair = (dist * (live[:, :, :, None] & live[:, :, None, :])).reshape(-1, 2, 25).argmax(2)
        u, v = np.indices(pair.shape)
        group = (dist[u, v, pair // 5] < dist[u, v, pair % 5]).reshape(-1, 10)
        push = g["step"][row, 0, -1] > 0.15

        def change(v, peer=peer):
            return np.take_along_axis(v, peer, axis=1)

        def team(x, group, push, other, fake):
            p = table(x)
            q = common(x)
            return dict(
                base=p,
                low=0.9 * p + 0.1 * q,
                shared=0.75 * p + 0.25 * q,
                half=0.5 * p + 0.5 * q,
                all=q,
                close=0.75 * p + 0.25 * divided(x, group),
                wrong=0.75 * p + 0.25 * divided(x, other),
                push=0.75 * p + 0.25 * divided(x, push),
                rotate=0.75 * p + 0.25 * divided(x, fake),
            )

        a, b = [
            team(*(v[:, start : start + 5] for v in [x, group, push, change(group), change(push)])) for start in [0, 5]
        ]

        def save(k, p, sl=sl):
            np.testing.assert_allclose(p @ np.c_[L, R], base[sl] @ np.c_[L, R], atol=1e-7)
            out.setdefault(k, np.empty_like(base))[sl] = p

        for key in a:
            if key == "base":
                continue
            if key == "shared":
                v = joint(a[key], b[key], m, True)
                store[sl] = v
                save(key, v.sum(1))
            else:
                save(key, joint(a[key], b[key], m))
        save("t", joint(a["shared"], b["base"], m))
        save("ct", joint(a["base"], b["shared"], m))
    for p in out.values():
        assert p.min() > -1e-9
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-7)
    np.savez(path(s), r=r, y=y, joint=store, **out)


def score():
    d = development()[0]
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = {k: f[k] for k in f.files if k != "joint"}
        r = z.pop("r")
        y = np.eye(36)[z.pop("y")]
        f = d.iloc[r]
        w = np.full(len(f), 1 / len(f))
        for task, F in dict(count=np.eye(36), side=DIRECTION, control=CONTROL, stack=STACK[:, None]).items():
            loss = {k: (((p - y) @ F) ** 2).sum(1) for k, p in z.items()}
            for ref, k in [("base", k) for k in z if k != "base"] + [
                ("mild", "shared"),
                ("shared", "close"),
                ("wrong", "close"),
                ("rotate", "push"),
            ]:
                a, b = loss[ref], loss[k]
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        ref=ref,
                        model=k,
                        n=len(r),
                        base=w @ a,
                        brier=w @ b,
                        gain=w @ (a - b),
                        **compare(f, a - b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tidepace.csv", index=False)
    print(
        df.query("task=='count' and split=='strict'")[
            ["ref", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opt = a.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
