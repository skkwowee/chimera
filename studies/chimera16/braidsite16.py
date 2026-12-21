"""Joint five-second C4 status, complete loss set and round winner.

Use preplant development pauses only. Fit C4 conditional on losses in
training. Enumerate 4,096 futures at inference, including any plant
before the round ends. A live carrier near site without a plant requires
both sides to survive. Route and movement features come from breachfield.
Use additive sums of individual exposure terms plus exact wipe flags.
The product control preserves the two predicted marginal distributions
while severing their association for the round calculation.
"""

import argparse

import numpy as np
import pandas as pd
from braidrate16 import path as previous
from braidtail16 import SPLITS
from breachfield16 import fields
from breachgrid16 import grid
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from leanforce16 import models
from order16 import weights
from replymix16 import load
from scipy.special import expit
from strandcount16 import C, T, branch_fields
from strandgrid16 import targets
from volleyfirst16 import folds
from weavegrid16 import CELL, COUNT, SETS


def path(split):
    return OUT / f"braidsite-{split}-local.npz"


def inputs():
    d, h, _, _ = development()
    t = grid()
    f = fields()
    r = t["r"]
    np.testing.assert_array_equal(r, f["r"])
    pre, x, z, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    line = np.c_[x[r], z["count"][r], z["skilled"][r, 0]]
    fixed = np.c_[f["state"], f["route"], f["velocity"], f["face"], f["lane"]]
    size = f["state"][:, 3:5]
    dead = targets()[r] > 0
    lost = dead.reshape(-1, 2, 5).sum(2)
    wipe = lost == size
    # Singleton features are cutoff contributions per player. Exclude
    # the two wipe flags, recomputed exactly at every possible roster.
    fields10 = np.concatenate([f["count"][:, 1:11][:, :, [0, 2, 3, 5]], f["names"][:, 1:11]], axis=2).astype(float)
    assert (lost <= size).all()
    total = np.einsum("njk,nj->nk", fields10, dead)
    label = t["state"]
    assert not (wipe.any(1) & np.isin(label, [1, 2])).any()
    access = np.c_[fixed, 2 * wipe, total]
    win = np.c_[line, branch_fields(size, lost[:, 0], lost[:, 1]), total, 3 * np.eye(4)[label, 1:]]
    return d, r, label, size, fields10, access, fixed, line, win


def build(split):
    d, r, label, size, roles, access, fixed, line, win = inputs()
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    ix = r[use]
    y = d.win.to_numpy()[r]
    laws = {k: np.load(OUT / f"braidrate-{split}-{k}-local.npy", mmap_mode="r") for k in ["pressure", "attack", "rate"]}
    with np.load(previous(split)) as f:
        np.testing.assert_array_equal(f["r"], ix)
        for name, p in laws.items():
            np.testing.assert_allclose(p @ SETS, f[name + "_risk"], atol=1e-7)
    out = {k: np.zeros((len(ix), 4)) for k in laws}
    values = {k: np.zeros(len(ix)) for k in [*laws, "product"]}
    done = np.zeros(len(ix), bool)
    for part, (a, b) in enumerate(groups):
        assert not (a & b).any()
        tr = np.flatnonzero(a)
        indices = np.flatnonzero(b)
        te = np.flatnonzero(b[use])
        assert not done[te].any()
        done[te] = True
        forms = []
        for cond, target in [(label >= 0, label > 0), (label > 0, label == 3), (np.isin(label, [1, 2]), label == 2)]:
            u = tr[cond[tr]]
            m = fitlog(access[u], target[u], 0.16)
            forms.append((m.coef_[0], m.intercept_[0]))
        m = fitlog(win[tr], y[tr])
        v = m.coef_[0]
        k = line.shape[1]
        shifts = 3 * np.r_[0, v[-3:]]
        for start in range(0, len(indices), 192):
            sl = slice(start, start + 192)
            i = indices[sl]
            row = te[sl]
            wipe = size[i, None, :] == COUNT
            terms = []
            w = fixed.shape[1]
            for beta, inter in forms:
                log = (fixed[i] @ beta[:w] + inter)[:, None] + 2 * (wipe @ beta[w : w + 2])
                terms.append(expit(log + (roles[i] @ beta[w + 2 :]) @ SETS.T))
            access_prob, plant, clear = terms
            near = access_prob * (1 - plant) * ~wipe.any(2)
            installed = access_prob * plant
            c4 = np.stack([1 - near - installed, near * (1 - clear), near * clear, installed], axis=2)
            base = (line[i] @ v[:k] + m.intercept_[0])[:, None]
            change = (branch_fields(size[i, None, None], T, C) @ v[k : k + 7]).reshape(len(i), 36)[:, CELL]
            logit = base + change + (roles[i] @ v[k + 7 : -3]) @ SETS.T
            prob = expit(logit[:, :, None] + shifts)
            integrated = (prob * c4).sum(2)
            for key, p in laws.items():
                out[key][row] = np.einsum("ni,nij->nj", p[row], c4)
                values[key][row] = (p[row] * integrated).sum(1)
            product = np.einsum("ni,nij->nj", laws["pressure"][row], prob)
            values["product"][row] = (product * out["pressure"][row]).sum(1)
        if part % 15 == 0:
            print(split, part, flush=True)
    assert done.all()
    for p in out.values():
        np.testing.assert_allclose(p.sum(1), 1)
        assert np.all(p >= -1e-9)
    np.savez(path(split), r=ix, **out, **{"win_" + k: v for k, v in values.items()})


def score():
    d = development()[0]
    g = grid()
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            z = dict(f)
        r = z["r"]
        frame = d.iloc[r]
        state = np.eye(4)[g["state"][np.searchsorted(g["r"], r)]]
        prior = load("breachflow", split, r)
        value = load("breachvalue", split, r)
        with np.load(previous(split)) as f:
            z["win_losses"] = f["pressure_win"]
        for key, old in [("earlier", "full"), ("direct", "direct")]:
            z[key] = prior[old]
            z["win_" + key] = value["full" if key == "earlier" else "wide"]
        for ref, key in [
            ("direct", "pressure"),
            ("earlier", "pressure"),
            ("earlier", "attack"),
            ("attack", "pressure"),
            ("rate", "pressure"),
            ("losses", "pressure"),
            ("product", "pressure"),
        ]:
            for task in ["state", "open", "plant", "win"]:
                if task != "win" and ref not in z:
                    continue
                if task == "win":
                    w = weights(frame)
                    truth = frame.win.to_numpy()
                    a = (z["win_" + ref] - truth) ** 2
                    b = (z["win_" + key] - truth) ** 2
                else:
                    w = np.ones(len(frame)) / len(frame)
                    k = dict(state=slice(None), open=slice(2, 3), plant=slice(3, 4))[task]
                    a = ((z[ref] - state)[:, k] ** 2).sum(1)
                    b = ((z[key] - state)[:, k] ** 2).sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(r),
                        base=w @ a,
                        score=w @ b,
                        gain=w @ (a - b),
                        **compare(frame, a - b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "braidsite.csv", index=False)
    print(
        df.query("split=='strict' and task in ['state','win']")[
            ["task", "ref", "model", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opts = a.parse_args()
    if opts.split:
        build(opts.split)
    else:
        if not opts.score:
            for name in SPLITS:
                build(name)
        score()
