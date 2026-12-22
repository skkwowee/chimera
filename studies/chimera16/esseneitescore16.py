"""Esseneite. Diagnostics given the new death and its finisher.

These comparisons are conditional on a true opposing gun kill.
Earlier damage categories and death timing are supervision, never
given at inference. Held predictions for every potential finisher
are combined separately with the complete Focus risk set. Include
Kosmochlor conditional probabilities as an external reference.
For the 13 classes assume its respondent and reply timing are
independent given a reply. This assumption does not enter separate
time and identity scores. Development only.
"""

import numpy as np
import pandas as pd
from enstatitefan16 import local
from esseneiterisk16 import BITS, FILE, OPP, outcome
from kosmochlorscore16 import FILE as PREV
from kosmochlorscore16 import OUT, assess_one, development, models, read, support


def rows(z, m, file=FILE):
    with np.load(file) as f:
        for key in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[key], z[key][m])
        h = f["row"], f["victim"], f["foe"]
    live = z["state"][np.arange(len(m))[:, None], local(z), 5][m] > 0
    good = live[:, :, None] & live[:, OPP]
    for q, v in zip(h, np.where(good), strict=True):
        np.testing.assert_array_equal(q, v)
    return h


def previous(z, m, s, idx):
    result = {}
    for k, v in models(PREV, z, m, s).items():
        if k not in ("cover", "direct"):
            continue
        t = v[idx[0], idx[1]].astype(float)
        kill = t[:, 10:20].reshape(-1, 5, 2)[np.arange(len(t)), idx[2]]
        dead = kill.sum(-1)
        late = t[np.arange(len(t)), 31 + idx[2]]
        when = np.c_[kill[:, 1] - late, late]
        by = t[:, 36:].reshape(-1, 5, 6)[np.arange(len(t)), idx[2]]
        frac = by / by.sum(1, keepdims=True).clip(1e-30)
        p = np.c_[kill[:, 0], (when[..., None] * frac[:, None]).reshape(-1, 12)] / dead[:, None].clip(1e-30)
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
        result["cover" if k == "cover" else "joint_direct"] = p
    return result


def terms(v):
    who = v[:, :13]
    u = who[:, 1:].reshape(-1, 2, 6)
    late = u[:, 1].sum(1)
    early = u[:, 0].sum(1)
    named = u[:, :, :5].sum(1)
    p = dict(
        full=who, early=early, late=late, reply=late + early, gun=named.sum(1), name=np.c_[named, 1 - named.sum(1)]
    )
    if v.shape[1] > 13:
        joint = v[:, 13:].reshape(-1, 2, 8)
        stage = joint.sum(1)
        p.update(
            state=stage,
            joint=v[:, 13:],
            quick=stage @ BITS[:, 0],
            victim=stage @ BITS[:, 1],
            ally=stage @ BITS[:, 2],
            injury=1 - stage[:, :2].sum(1),
            cost=joint[:, 1, 2:].sum(1),
            help=joint[:, 1, 4:].sum(1),
            clean=joint[:, 0, :2].sum(1),
        )
    return p


def actual(a, b):
    return np.c_[np.eye(13)[b], np.eye(16)[8 * (b > 0) + a]]


def main():
    z = read()
    m = z["dt"] == 16
    idx = rows(z, m)
    d, code, who, lag, end = outcome(z)
    death = d[m]
    i, j, k = np.where(death)
    slot = local(z)[m][i, OPP[j, k]]
    low = z["state"][m][i, slot, 5] <= 50
    a, b = code[m][death], who[m][death]
    y = terms(actual(a, b))
    h = support(z, m)
    ready = h["ready"][i, j, k].any(1)
    threat = h["threat"][i, j, k]
    frame = development()[0].iloc[z["r"][m][i]].reset_index(drop=True)
    here = dict(r=z["r"][m][i])
    groups = dict(
        all=np.ones(len(i), bool),
        ready=ready,
        hidden=~ready,
        open=threat,
        low=low,
        high=~low,
        first=j == z["killer"][m][i] % 5 + 5,
    )
    result = []
    print("count", np.bincount(a), "falls", np.bincount(a[b > 0], minlength=8), flush=True)
    for s in ("strict", "teams", "maps"):
        v = {k: u[death[idx]] for k, u in models(FILE, z, m, s).items()}
        v.update(previous(z, m, s, (i, j, k)))
        p = {k: terms(u) for k, u in v.items()}
        for tag, h in groups.items():
            if s != "strict" and tag != "all":
                continue
            for task, t in y.items():
                if tag != "all" and task not in ("reply", "name", "cost"):
                    continue
                q = {k: u[task] for k, u in p.items() if task in u}
                assess_one(result, here, frame, s, h, tag, task, t, q, "chain")
        print(s, {k: round(float(((u["reply"] - y["reply"]) ** 2).mean()), 7) for k, u in p.items()}, flush=True)
    pd.DataFrame(result).to_csv(OUT / "esseneitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
