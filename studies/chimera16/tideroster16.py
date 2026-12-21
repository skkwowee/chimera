"""Forecast the local numbers at five seconds from 1,024 survival sets.

For each possible roster, convolve five independent presence forecasts
per team. Keep the joint distribution of loss counts and local counts.
As a tactical sensitivity check, perturb every survivor's probability in
a team by the same signed fraction of p(1-p). Equal weight on both signs
preserves the player marginals while correlating presence. Try shared,
opposing or separate signs across sides. A cyclic assignment preserves
the loss counts but changes which team member can arrive.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development
from strandfit16 import SPLITS
from tidezone16 import labels
from tidezone16 import path as individual
from weavegrid16 import SETS

LOSS = SETS[:32, :5].astype(int)
N = LOSS.sum(1)
L, R = np.indices((6, 6)).reshape(2, 36)
DIRECTION = np.eye(3)[1 + np.sign(L - R)]
CONTROL = np.eye(4)[2 * (L > 0) + (R > 0)]
STACK = (L >= 2) & (R == 0)


def path(s):
    return OUT / f"tideroster-{s}-local.npz"


def table(x):
    n = len(x)
    p = np.ones((n, 32, 1))
    for j in range(5):
        q = x[:, j, None, None] * (1 - LOSS[None, :, j, None])
        nxt = np.zeros((n, 32, j + 2))
        nxt[:, :, 1:] = p * q
        nxt[:, :, :-1] += p * (1 - q)
        p = nxt
    return p


def independent(x):
    p = np.ones((len(x), 1))
    for col in x.T:
        nxt = np.zeros((len(x), p.shape[1] + 1))
        nxt[:, 1:] = p * col[:, None]
        nxt[:, :-1] += p * (1 - col[:, None])
        p = nxt
    return p


def product(x):
    a = independent(x[:, :5])
    b = independent(x[:, 5:])
    return (a[:, :, None] * b[:, None, :]).reshape(-1, 36)


def joint(a, b, m, counts=False):
    # Weavegrid encodes T slots in the five least significant bits.
    # Aggregate loss count then remaining local count independently per side.
    if counts:

        def join(u):
            z = np.zeros((len(u), 32, 6, 6))
            z[:, np.arange(32), N] = u
            return z.reshape(len(u), 32, 36)

        v = join(a).swapaxes(1, 2) @ m @ join(b)
        return v.reshape(len(v), 6, 6, 6, 6).transpose(0, 1, 3, 2, 4).reshape(len(v), 36, 36)
    return (a.swapaxes(1, 2) @ m @ b).reshape(len(m), 36)


def run(s):
    g, t = data()
    with np.load(individual(s)) as f:
        z = dict(f)
    r = z["r"]
    ix = np.searchsorted(g["r"], r)
    law = np.load(OUT / f"braidrate-{s}-pressure-local.npy", mmap_mode="r")
    np.testing.assert_allclose(law @ SETS, z["risk"], atol=1e-8)
    area, now, _ = labels(g, t)
    y = area[ix].reshape(-1, 2, 5).sum(2) @ [6, 1]
    x = z["full"]
    prob = x * (1 - z["risk"])
    out = dict(direct=product(z["direct"]), product=product(prob))
    store = np.empty((len(r), 36, 36), dtype="f")
    for start in range(0, len(r), 512):
        u = slice(start, start + 512)
        m = law[u].reshape(-1, 32, 32).transpose(0, 2, 1)
        v = x[u]
        a, b = table(v[:, :5]), table(v[:, 5:])
        full = joint(a, b, m, True)
        store[u] = full
        base = full.sum(1)
        np.testing.assert_allclose(base, joint(a, b, m), atol=1e-9)
        np.testing.assert_allclose(base @ np.c_[L, R], prob[u].reshape(-1, 2, 5).sum(2), atol=1e-7)
        # Verify that integrating step-by-step leaves death counts intact.
        unit = np.eye(6)[N]
        np.testing.assert_allclose(full.sum(2), (unit.T @ m @ unit).reshape(-1, 36), atol=1e-8)

        def save(k, p, u=u):
            out.setdefault(k, np.empty((len(r), 36)))[u] = p

        save("full", base)
        peer = g["peer"][ix[u]]
        v2 = np.take_along_axis(v, peer, axis=1) * g["live"][ix[u]]
        np.testing.assert_allclose(v2.reshape(-1, 2, 5).sum(2), v.reshape(-1, 2, 5).sum(2))
        save("rotate", joint(table(v2[:, :5]), table(v2[:, 5:]), m))
        for k in ("static", "aim", "move", "wrong", "prior", "peer"):
            p = z[k][u]
            save(k, joint(table(p[:, :5]), table(p[:, 5:]), m))
        swing = 0.8 * v * (1 - v)
        lo, hi = v - swing, v + swing
        al, bl = table(lo[:, :5]), table(lo[:, 5:])
        ah, bh = table(hi[:, :5]), table(hi[:, 5:])
        for key, p in dict(
            team=joint(0.5 * (al + ah), 0.5 * (bl + bh), m),
            same=0.5 * (joint(al, bl, m) + joint(ah, bh, m)),
            opposed=0.5 * (joint(ah, bl, m) + joint(al, bh, m)),
        ).items():
            np.testing.assert_allclose(p @ np.c_[L, R], base @ np.c_[L, R], atol=1e-8)
            save(key, p)
    np.testing.assert_allclose(out["team"], 0.5 * (out["same"] + out["opposed"]), atol=1e-8)
    for p in out.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-7)
        assert p.min() > -1e-9
    np.savez(path(s), r=r, y=y, joint=store, prob=prob, now=now[ix], **out)


def score():
    rows = []
    d = development()[0]
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = {k: f[k] for k in f.files if k not in ("joint", "now", "prob")}
        r = z.pop("r")
        ids = z.pop("y")
        truth = np.eye(36)[ids]
        for task, projection in dict(count=np.eye(36), side=DIRECTION, control=CONTROL, stack=STACK[:, None]).items():
            err = {k: (((p - truth) @ projection) ** 2).sum(1) for k, p in z.items()}
            frame = d.iloc[r]
            w = np.full(len(r), 1 / len(r))
            for k in err:
                if k == "full":
                    continue
                ref, model = ("full", k) if k in ("same", "opposed", "team") else (k, "full")
                a, b = err[ref], err[model]
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        ref=ref,
                        model=model,
                        n=len(r),
                        base=w @ a,
                        brier=w @ b,
                        gain=w @ (a - b),
                        **compare(frame, a - b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tideroster.csv", index=False)
    print(
        df.query("split=='strict' and task in ['count','side'] and ref in ['full','product','direct','rotate']")
        .iloc[:, :8]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if not args.score:
        for s in [args.split] if args.split else SPLITS:
            run(s)
    if not args.split:
        score()
