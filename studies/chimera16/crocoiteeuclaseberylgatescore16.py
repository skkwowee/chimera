"""Score conditional contact outcomes and first-helper identity separately."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatenet16 import FILE, FRESH, MODES, OUT, SPLITS
from crocoiteeuclaseioliterace16 import CUE
from crocoiteeuclaseopalscore16 import load, score
from crocoitefeedscore16 import units


def scopes(c):
    fresh = c["unique"] & ~c["prior"]
    multi = fresh & c["help"] & (c["live"].sum(1) >= 2)
    w = c["winner"]

    def other(x):
        return (x * w).sum(1, keepdims=True)

    visible = c["visible"]
    dist = c["range"].clip(min=1)
    angle = c["angle"]
    similar = (
        c["live"]
        & ~w
        & (visible == other(visible))
        & (np.abs(angle - other(angle)) <= 30)
        & (np.abs(np.log(dist / other(dist).clip(min=1))) <= np.log(2))
    )
    return dict(unique=c["unique"], fresh=fresh, multi=multi, matched=multi & similar.any(1))


def normalize(v):
    return v / v.sum(1, keepdims=True).clip(min=1e-20)


def error(p, w):
    best = p == p.max(1, keepdims=True)
    return 1 - (normalize(best) * w).sum(1)


def metrics(c, p):
    p = p.astype(float)
    q = p.sum(2)
    who = normalize(q)
    timing = p.sum(1)
    help = q.sum(1)
    w = c["winner"]
    y = np.stack([c["before"], c["after"]], 1)
    mark = np.where(c["tie"], help, (timing * y).sum(1))
    likelihood = np.where(c["help"], mark, 1 - help)
    joint = (p * w[:, :, None]).sum(1)
    likelihood_full = np.where(c["help"], np.where(c["tie"], joint.sum(1), (joint * y).sum(1)), 1 - help)
    proper = np.c_[
        (help - c["help"]) ** 2,
        (timing - y) ** 2,
        -np.log(likelihood.clip(1e-12)),
        -np.log(likelihood_full.clip(1e-12)),
    ]
    rank = np.c_[error(who, w), ((who - w) ** 2).sum(1), -np.log((who * w).sum(1).clip(1e-12))]
    return proper, rank


def evaluate(file, modes, ref, suffix, refresh=None):
    _, _, d, _ = load()
    with np.load(CUE) as a:
        c = dict(a)
    if refresh is not None:
        with np.load(refresh) as fresh:
            c.update(dict(fresh))
    masks = scopes(c)
    ids, r = np.unique(c["rid"], return_inverse=True)
    print({k: (v.sum(), len(np.unique(r[v]))) for k, v in masks.items()})
    valid = units(dict(r=ids), r, {k: masks[k] & ~c["tie"] for k in ("unique", "fresh")})
    selected = units(dict(r=ids), r, {k: masks[k] for k in ("multi", "matched")})
    rows = []
    with np.load(file) as f:
        for split in SPLITS:
            outcome = {}
            rank = {}
            for mode in modes:
                outcome[mode], rank[mode] = metrics(c, f[split + "_" + mode])
            score(rows, d, valid, split, "support", outcome, ["help", "before", "after", "log", "full_log"], ref)
            score(rows, d, selected, split, "identity", rank, ["error", "brier", "log"], ref)
            naive = {k: np.where(c["live"], -c[k], -np.inf) for k in ("distance", "range", "angle")}
            top = {k: v[:, :1] for k, v in rank.items()}
            top.update({k: error(v, c["winner"])[:, None] for k, v in naive.items()})
            score(rows, d, selected, split, "choice", top, ["error"], "distance")
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseberylgate" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, MODES, "race", "score", FRESH)
