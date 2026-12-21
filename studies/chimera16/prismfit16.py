"""A three-second first exchange for each living player.

Estimate activation, conditional opponent choice, and direction of first
damage within that personal exchange. The estimators can disagree on who
moves first because an opponent can be involved with someone else. They
do not impose independence on the match. Include no damage as an outcome.
All 207,968 live player-pauses enter the score with equal weight. Refit
the opponent model using speed and geometry, current facing, delayed or
teammate facing, and the full sight and cue state. Other factors remain
fixed within that comparison. Split ties across direction and opponent.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from prismboard16 import labels, load
from scipy.special import expit, softmax
from strandfit16 import SPLITS
from triggerrank16 import fit
from volleyfirst16 import folds


def path(split):
    return OUT / f"prismfit-{split}-local.npz"


def inputs(z):
    state = z["state"]
    b = z["base"]
    pose = z["pose"]
    motion = z["motion"]
    cue = z["cue"]
    sight = z["aim"]
    # Summaries over legal opponents. All invalid rows were zeroed.
    geometry = b[:, :, [0, 2, 4, 5, 7, 8]]
    x = np.concatenate(
        [
            geometry,
            motion[:, :, [0, 1, 4]],
            pose[:, :, [0, 1, 2, 7, 8, 9, 10]],
            sight,
            cue[:, :, [0, 1, 4, 6, 7, 8, 9]],
        ],
        axis=2,
    )
    activation = np.c_[state, x.max(1), x[:, :, [0, 1, 6, 9, 10, 12, 13, 16, 17]].sum(1)]
    rank = dict(
        geometry=["base", "motion"],
        prior=["base", "motion", "prior"],
        peer=["base", "motion", "swap"],
        angles=["base", "motion", "pose"],
        full=["base", "motion", "pose", "aim", "cue"],
    )
    direction = np.concatenate([b, pose, sight, cue, motion], axis=2)
    return activation, rank, direction


def build(split):
    d = development()[0]
    z = load()
    rows = z["row"]
    use, groups = folds(d, z["r"], len(load_forecasts()[0]), split)
    valid = z["valid"]
    y = labels(z)
    active = y[:, 10] == 0
    both = y[:, :5] + y[:, 5:10]
    sel = active & (valid.sum(1) > 1)
    x, forms, duel = inputs(z)
    other = np.broadcast_to(z["state"][:, None, :], (*duel.shape[:2], z["state"].shape[1]))
    obs, target = np.where(both > 0)
    outcome = y[obs, target] / both[obs, target]
    known = (outcome == 1) | (outcome == 0)
    sample = np.c_[duel[obs, target], other[obs, target]].astype(float)
    if split != "strict":
        forms = {k: forms[k] for k in ["geometry", "angles", "full"]}
    predictors = {k: np.concatenate([z[a][sel] for a in fields], axis=2) for k, fields in forms.items()}
    choice = {k: np.zeros_like(both) for k in forms}
    hit = np.zeros(len(rows))
    who = np.zeros_like(both)
    seen = np.zeros(len(rows), bool)
    vx = valid[sel]
    vy = both[sel]
    for i, (a, b) in enumerate(groups):
        tr, te = a[rows], b[rows]
        assert not (seen & te).any()
        seen[te] = True
        m = fitlog(x[tr], active[tr], 0.06)
        hit[te] = m.predict_proba(x[te])[:, 1]
        keep = tr[obs] & known
        m = fitlog(sample[keep], outcome[keep], 0.12)
        beta = m.coef_[0]
        j = duel.shape[2]
        score = duel[te] @ beta[:j] + (z["state"][te] @ beta[j:] + m.intercept_[0])[:, None]
        who[te] = expit(score) * valid[te]
        train = tr[sel]
        for k, fields in forms.items():
            beta = fit(predictors[k][train], vx[train], vy[train])
            design = np.concatenate([z[v][te] for v in fields], axis=2)
            choice[k][te] = softmax(np.where(valid[te], design @ beta, -np.inf), axis=1)
        if i % 10 == 0:
            print(split, i, flush=True)
    np.testing.assert_array_equal(seen, use[rows])
    assert ((hit[seen] > 0) & (hit[seen] < 1)).all()
    for p in choice.values():
        np.testing.assert_allclose(p[seen].sum(1), 1)
        assert not p[~valid].any()
    np.savez(path(split), use=use, hit=hit[seen], who=who[seen], **{k: p[seen] for k, p in choice.items()})


def held(split, z):
    with np.load(path(split)) as f:
        a = dict(f)
    mask = a["use"][z["row"]]
    return a, mask


def predict(a, key="full"):
    h = a["hit"][:, None]
    p = a[key] * h
    q = a["who"]
    value = np.c_[p * q, p * (1 - q), 1 - h]
    np.testing.assert_allclose(value.sum(1), 1)
    return value


def score():
    z = load()
    d = development()[0]
    labels_all = labels(z)
    rows = []
    for split in SPLITS:
        a, m = held(split, z)
        frame = d.iloc[z["r"][z["row"][m]]]
        y = labels_all[m]
        pair = y[:, :5] + y[:, 5:10]
        other = (z["valid"][m].sum(1) > 1) & (y[:, 10] == 0)
        masks = dict(all=m[m])
        if split == "strict":
            masks.update(crowd=(z["aim"][m, :, 0] > 0).sum(1) > 1, blocked=~(z["base"][m, :, 2] > 0).any(1))
        losses = {}
        for k in ["geometry", "prior", "peer", "angles", "full"]:
            if k not in a:
                continue
            p = predict(a, k)
            top = pair[np.arange(len(y)), a[k].argmax(1)]
            losses[k] = dict(person=((p - y) ** 2).sum(1), target=((a[k] - pair) ** 2).sum(1), miss=1 - top)
        for scope, sel in masks.items():
            for task in losses["full"]:
                keep = sel if task == "person" else sel & other
                fr = frame.iloc[keep]
                w = np.ones(len(fr)) / len(fr)
                for ref, key in [
                    ("geometry", "angles"),
                    ("peer", "angles"),
                    ("prior", "angles"),
                    ("angles", "full"),
                    ("geometry", "full"),
                ]:
                    if ref not in losses:
                        continue
                    old = losses[ref][task][keep]
                    new = losses[key][task][keep]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            ref=ref,
                            model=key,
                            n=len(fr),
                            base=w @ old,
                            score=w @ new,
                            gain=w @ (old - new),
                            **compare(fr, old - new, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prismfit.csv", index=False)
    print(
        df.query("split=='strict' and scope=='all'")[
            ["task", "ref", "model", "n", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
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
