"""Predict the first personal exchange, opponent, direction and time.

At every preplant pause, each living player can initiate or receive
the next firearm damage against one of five opponents, or do neither.
Separate under one second from one through three. Fit a common hazard
and a timing model given contact. Compare one choice model for all
times against two separate fits for opponent and damage direction.
No realized time or opponent selects a prediction. Split ties evenly.
For each projection refit all components with the same base inputs.
Reversed and reassigned controls retain the lateral rays.
A follow-up fused fit keeps the prism movement and facing interactions
that the initial projection comparison left out.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from prismboard16 import BACK, labels, load
from prismfit16 import held, predict
from scipy.special import expit, softmax
from strandfit16 import SPLITS
from triggerrank16 import fit
from volleyfirst16 import folds

MODES = ("both", "static", "forward", "side", "reverse", "rotate", "silent")


def path(split, mode):
    return OUT / f"apexfit-{mode}-{split}-local.npz"


def board(z, mode):
    live = z["valid"]
    with np.load(OUT / "apexray-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        rays = f["rays"]
    face = z["pose"]
    a, b = face[:, :, 0], face[:, :, 1]
    near = z["base"][:, :, 0]
    # Exclude the existing pose block's two motion interactions.
    cols = [z["base"], face[:, :, :9], face[:, :, 11:], z["aim"]]
    if mode != "silent":
        cols.append(z["cue"])

    def stack(*u):
        return np.stack(u, 2).astype("f")

    def actor(v):
        return v.reshape(len(rays), 10, 5, 3, 3)[z["row"], z["owner"]]

    def block(k):
        v = rays[:, :, k]
        if v.ndim == 5:
            v = v.any(2)
        out = actor(v)
        back = actor(v[:, BACK])[..., [1, 0, 2]]
        line = out | back
        either = line.any((2, 3))
        soon = line[:, :, 0].any(2)
        both = line[:, :, :, 2].mean(2)
        u = out.mean((2, 3))
        t = back.mean((2, 3))
        assert not either[~live].any()
        return stack(
            either,
            soon,
            both,
            line[:, :, :, 0].mean(2),
            line[:, :, :, 1].mean(2),
            either * near,
            both * near,
            a * u,
            b * t,
            a * either,
            b * either,
            (a + b) * soon,
            a * b * either,
            u - t,
        )

    motion = []
    if mode not in ("static", "side"):
        motion.append(block(dict(reverse=1, rotate=2).get(mode, 0)))
    if mode not in ("static", "forward"):
        motion.append(block(slice(3, 5)))
    # Current opportunities and opponents already exposed.
    pool = [z["base"][:, :, [0, 2, 4, 5, 7, 8]], face[:, :, [0, 1, 2, 5, 6, 7, 8]], z["aim"]]
    if mode != "silent":
        pool.append(z["cue"][:, :, [0, 1, 4, 6, 7, 8, 9]])
    base = np.concatenate(pool, 2)
    summary = [z["state"], base.max(1), base[:, :, [0, 1, 6, 7, 8, 11, 12, 13, 14]].sum(1)]
    if mode == "fused":
        cols.extend([z["motion"], face[:, :, 9:11]])
        extra = np.concatenate([z["motion"][:, :, [0, 1, 4, 5]], face[:, :, 9:11]], 2)
        summary.extend([extra.max(1), extra[:, :, [0, 4, 5]].sum(1)])
    for v in motion:
        summary.extend([v[:, :, :13].max(1), v[:, :, [0, 2, 11]].sum(1)])
    return np.column_stack(summary).astype(float), np.concatenate(cols + motion, 2)


def build(split, mode):
    d = development()[0]
    z = load()
    x, f = board(z, mode)
    valid = z["valid"]
    y = labels(z)
    pair = y[:, :5] + y[:, 5:10]
    active = y[:, 10] == 0
    early = z["time"].min(1) < 64
    row = z["row"]
    obs, target = np.where(pair > 0)
    dealt = y[obs, target] / pair[obs, target]
    known = (dealt == 1) | (dealt == 0)
    sample = np.c_[f[obs, target], z["state"][obs]].astype(float)
    use, groups = folds(d, z["r"], len(load_forecasts()[0]), split)
    hit = np.zeros(len(row))
    timing = np.zeros_like(hit)
    choices = np.zeros((3, len(row), 5))
    who = np.zeros_like(choices)
    seen = np.zeros(len(row), bool)
    for i, (a, b) in enumerate(groups):
        tr, te = a[row], b[row]
        assert not (seen & te).any()
        seen[te] = True
        hit[te] = fitlog(x[tr], active[tr], 0.06).predict_proba(x[te])[:, 1]
        train = tr & active
        timing[te] = fitlog(x[train], early[train], 0.08).predict_proba(x[te])[:, 1]
        for j, m in enumerate([train, train & early, train & ~early]):
            sel = m & (valid.sum(1) > 1)
            beta = fit(f[sel], valid[sel], pair[sel])
            choices[j, te] = softmax(np.where(valid[te], f[te] @ beta, -np.inf), axis=1)
            ok = m[obs] & known
            clf = fitlog(sample[ok], dealt[ok], 0.12)
            beta = clf.coef_[0]
            k = f.shape[2]
            raw = f[te] @ beta[:k] + (z["state"][te] @ beta[k:] + clf.intercept_[0])[:, None]
            who[j, te] = expit(raw) * valid[te]
        if i % 10 == 0:
            print(mode, split, i, flush=True)
    np.testing.assert_array_equal(seen, use[row])
    np.testing.assert_allclose(choices[:, seen].sum(2), 1)
    assert ((hit[seen] > 0) & (hit[seen] < 1)).all()
    np.savez(path(split, mode), use=use, hit=hit[seen], timing=timing[seen], choices=choices[:, seen], who=who[:, seen])


def read(split, mode="both"):
    with np.load(path(split, mode)) as f:
        return dict(f)


def joint(f, ordered=True):
    p = []
    for k in (1, 2):
        j = k if ordered else 0
        w = f["timing"] if k == 1 else 1 - f["timing"]
        mass = f["choices"][j] * (w * f["hit"])[:, None]
        q = f["who"][j]
        p.extend([mass * q, mass * (1 - q)])
    out = np.column_stack([*p, 1 - f["hit"]])
    np.testing.assert_allclose(out.sum(1), 1)
    return out


def total(y):
    return np.c_[y[:, :10] + y[:, 10:20], y[:, 20]]


def target(z):
    y = labels(z)
    a = (z["time"].min(1) < 64)[:, None]
    return np.c_[a * y[:, :10], ~a * y[:, :10], y[:, 10]]


def losses(p, y):
    return dict(
        person=((total(p) - total(y)) ** 2).sum(1),
        timed=((p - y) ** 2).sum(1),
        early=((p[:, :10] - y[:, :10]) ** 2).sum(1),
        late=((p[:, 10:20] - y[:, 10:20]) ** 2).sum(1),
        contact=(p[:, -1] - y[:, -1]) ** 2,
    )


def score():
    z = load()
    d = development()[0]
    y = target(z)
    rows = []
    for split in SPLITS:
        prior, m = held(split, z)
        f = read(split)
        np.testing.assert_array_equal(prior["use"], f["use"])
        old = ((predict(prior) - total(y[m])) ** 2).sum(1)
        fixed = joint(f, False)
        models = dict(prism=dict(person=old), shared=losses(fixed, y[m]), both=losses(joint(f), y[m]))
        if split == "strict":
            for mode in MODES[1:]:
                models[mode] = losses(joint(read(split, mode)), y[m])
        fr = d.iloc[z["r"][z["row"][m]]]
        w = np.ones(len(fr)) / len(fr)
        for key, ref in models.items():
            if key == "both":
                continue
            for task, a in ref.items():
                b = models["both"][task]
                rows.append(
                    dict(
                        split=split,
                        ref=key,
                        task=task,
                        n=len(a),
                        base=w @ a,
                        score=w @ b,
                        gain=w @ (a - b),
                        **compare(fr, a - b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apexfit.csv", index=False)
    print(df.query("task=='person' or (task=='timed' and split=='strict')").iloc[:, :7].round(7).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--mode", choices=(*MODES, "fused"))
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    args = a.parse_args()
    if not args.score:
        for split in [args.split] if args.split else SPLITS:
            for mode in [args.mode] if args.mode else ((*MODES, "fused") if split == "strict" else ["both", "fused"]):
                build(split, mode)
    if not args.mode and not args.split:
        score()
