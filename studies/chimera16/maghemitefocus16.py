"""Maghemite. Score who engages which opponent.

Primary comparison is the 26-way first directed gun HP distribution
at tick 16, Link against Direct. The quiet-gun definition applies
to the damage dealer. The first player taking damage need not be
the original killer. Also compare an identity-destroying pooled
refit, motion controls, and a post-fit permutation of the names
of the original killer's teammates. That permutation preserves
both actor probability and the probability of hitting the killer.
Compare trade by any living rival and subsequent trader survival
on these same readings. Exploratory multi-clock spectator study.
Series resampling holds all fitted forecasts fixed. Development only.
"""

import numpy as np
import pandas as pd
from hausmannitescore16 import FILE as PRIOR
from hausmannitescore16 import decode
from maghemitepair16 import FILE, OUT, development, read, target
from maghemitescore16 import BASE, STEP, actor, assess_one, gather, sections


def actors(z):
    victim = np.arange(5) + 5 * (z["killer"][:, None] >= 5)
    current = z["state"][np.arange(len(victim))[:, None], victim, 5] > 0
    other = current & (victim != z["killer"][:, None])
    order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
    roll = (np.arange(5) + 1 + other[:, order].argmax(2)) % 5
    return other, np.where(other, roll, np.arange(5))


def terms(z, w):
    fire = w[:, :6]
    hp = w[:, 6:32]
    pair = hp[:, :25].reshape(-1, 5, 5)
    receiving = pair.sum(1)
    killer = receiving[np.arange(len(w)), z["killer"] % 5]
    out = decode(w[:, 32:])
    return dict(
        fire=fire,
        edge=hp,
        source=np.c_[pair.sum(2), hp[:, 25]],
        victim=np.c_[receiving, hp[:, 25]],
        killer=killer,
        other=1 - hp[:, 25] - killer,
        any=1 - hp[:, 25],
        joint=out["joint"],
        actor=out["actor"],
        safe=out["safe"],
        double=out["double"],
        survive=out["survive"],
    )


def forecasts(z, s):
    q = gather(FILE, z, s)
    q["mean"] = (q["link"] + q["direct"]) / 2
    return q


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    quiet, hit, y = target(z)
    other, roll = actors(z)
    actual = terms(z, y)
    rows = []
    for s in ("strict", "teams", "maps"):
        q = forecasts(z, s)
        v = q["link"].copy()
        a = v[:, 6:31].reshape(-1, 5, 5)
        a[:] = np.take_along_axis(a, roll[:, None, :], axis=2)
        q["permute"] = v
        models = {k: terms(z, w) for k, w in q.items()}
        np.testing.assert_allclose(models["link"]["source"], models["permute"]["source"], atol=1e-7)
        old = gather(PRIOR, z, s)
        base = gather(BASE, z, s)
        for t in STEP:
            if t != 16 and s != "strict":
                continue
            masks = dict(sections(z, quiet, t))
            if t == 16:
                masks["alternatives"] = masks["tick16"] & (other.sum(1) >= 2)
            for tag, m in masks.items():
                for task, b in actual.items():
                    if tag != "tick16" and task not in ("fire", "edge", "victim", "actor", "other"):
                        continue
                    p = {
                        k: w[task]
                        for k, w in models.items()
                        if tag == "tick16" or k in ("link", "direct", "pool", "permute", "mute", "wrong")
                    }
                    if task not in ("edge", "victim"):
                        p.pop("permute", None)
                    if task == "fire":
                        p.update({k + "_prior": actor(base[k][:, 0]) for k in ("onset", "direct") if k in base})
                    if task in ("actor", "joint", "safe", "double", "survive"):
                        p.update({k + "_prior": decode(old[k])[task] for k in ("stage", "direct")})
                    assess_one(rows, z, frame, s, m, tag, task, b, p, "link")
                if tag in ("tick16", "alternatives"):
                    print(s, tag, m.sum(), actual["any"][m].sum(), actual["other"][m].sum(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "maghemitefocus.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
