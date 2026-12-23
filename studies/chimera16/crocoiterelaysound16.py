"""Can an ally's next shot or turn be anticipated from nearby enemy events?

At +16 both duelists are alive and the observer is a different living
victim-side player with no shots in -31..+16. Measure any shot +17..48
or first sampled yaw change >=12 degrees at +24,32,40,48 while alive.
Do not require future survival. Inputs end at +16 inclusive.

Enemy shot/step counts from +1..16 are weighted using +16 range and
orientation. Older uses -15..0 counts with identical current geometry.
Wrong permutes counts among living enemies, preserving side totals.
Dark restricts evaluation to no clear opponent head/torso ray at +16.
Sight estimates and event proxies cannot establish individual perception.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import rotate
from crocoitepulseally16 import at, degrees, development, events, g, m, plans, refresh, sample, wrap
from crocoitepulsenet16 import eligible


def prepare(z):
    a, b, c = [at(z, h) for h in (-1, 8, 16)]
    count = events(z)
    slot = np.arange(10)
    victim = z["j"][:, None]
    live = c[:, :, 5] > 0
    mask = eligible(z)[:, None] & live & (slot != victim) & (slot // 5 == victim // 5) & (count("shot", -32, 16) == 0)
    r, u = np.where(mask)
    other = live[r] & (slot // 5 != u[:, None] // 5)
    dist = np.linalg.norm(c[r, :, :3] - c[r, u, None, :3], axis=2)
    clear, smoke = refresh(z)[r, 1, u].transpose(2, 0, 1)
    clear = clear & other
    reach = np.exp(-dist / 850) * other
    aim = degrees(c)
    ready = np.exp(-aim[r, u] / 16) * other
    danger = np.exp(-aim[r, :, u] / 16) * other
    base = np.c_[
        u < 5,
        c[r, u, 5],
        c[r, u, 7],
        c[r, u, 8].clip(0, 30),
        c[r, u, 9],
        c[r, u, 14] > 0,
        count("take", -16, 16)[r, u],
        count("step", -16, 16)[r, u],
        z["dmg"][r],
        np.exp(-np.linalg.norm(c[r, u, :3] - c[r, z["j"][r], :3], axis=1) / 600),
        other.sum(1),
        reach.max(1),
        reach.sum(1),
        ready.max(1),
        danger.max(1),
    ]

    def move(x, y):
        yaw = abs(wrap(y[r, u, 3] - x[r, u, 3]))
        return np.c_[np.linalg.norm(y[r, u, :3] - x[r, u, :3], axis=1), np.log1p(yaw), yaw >= 12]

    movement = np.c_[move(a, b), move(b, c)]
    sight = np.c_[
        clear.sum(1), (smoke & other).sum(1), (ready * clear).max(1), (danger * clear).max(1), (reach * clear).max(1)
    ]
    peer = rotate(live)[r]

    def cue(k, mode="now"):
        v = (count(k, -16, 0) if mode == "old" else count(k, 0, 16))[r].clip(0, 3)
        if mode == "wrong":
            v = np.take_along_axis(v, peer, 1)
        w = reach * v
        return np.c_[w.max(1), w.sum(1), (w * ready).sum(1), (w * danger).sum(1)]

    def audio(mode):
        return np.c_[cue("shot", mode), cue("step", mode)]

    state = np.c_[base, movement, sight]
    now = audio("now")
    arms = dict(
        full=np.c_[state, now],
        mute=state,
        noshot=np.c_[state, cue("step")],
        nostep=np.c_[state, cue("shot")],
        wrong=np.c_[state, audio("wrong")],
        older=np.c_[state, audio("old")],
        blind=np.c_[base, movement, now],
        still=np.c_[base, sight, now],
    )
    turn = np.zeros(len(r), bool)
    for h in (24, 32, 40, 48):
        v = at(z, h)[r, u]
        turn |= (v[:, 5] > 0) & (abs(wrap(v[:, 3] - c[r, u, 3])) >= 12)
    outcomes = np.c_[count("shot", 16, 48)[r, u] > 0, turn].astype(float)
    dark = mask.copy()
    dark[r, u] = ~clear.any(1)
    multi = mask.copy()
    multi[r, u] = other.sum(1) > 1
    return r, u, arms, outcomes, dict(all=mask, dark=dark, multi=multi)


def main():
    d, z = development()[0], sample()
    r, u, arms, y, masks = prepare(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        ps = {}
        for name, x in arms.items():
            if split != "strict" and name in ("still", "older", "blind"):
                continue
            p = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                train, test = tr[r], te[r]
                a, st = m.transform(x, train)
                coefs = np.stack([m.logistic(a, target[train], penalty=65) for target in y.T], 1)
                p[test] = m.expit(st(x[test]) @ coefs)
            ps[name] = p
        for scope, mask in masks.items():
            rr, reduce = plans(z, mask.any(1))["round"]
            w = mask[r, u] / mask.sum(1)[r].clip(1)

            def avg(v, w=w, reduce=reduce):
                return reduce(np.column_stack([np.bincount(r, weights=w * arr, minlength=len(z["r"])) for arr in v.T]))

            err = {key: avg((v - y) ** 2) for key, v in ps.items()}
            names = ["shot", "turn"]
            for key, v in err.items():
                if key != "full":
                    g.summarize(
                        rows,
                        d.iloc[rr].reset_index(drop=True),
                        "cue",
                        split,
                        scope,
                        key + "_vs_full",
                        names,
                        v,
                        err["full"],
                    )
            for j, k in enumerate(names):
                rows.append(
                    dict(
                        panel="rate",
                        split=split,
                        scope=scope,
                        design="full",
                        endpoint=k,
                        n=len(rr),
                        candidates=int(mask.sum()),
                        forecast=avg(ps["full"])[:, j].mean(),
                        observed=avg(y)[:, j].mean(),
                    )
                )
            if scope == "all":
                print(
                    split, len(rr), mask.sum(), {key: v.mean(0).round(6).tolist() for key, v in err.items()}, flush=True
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelaysound.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
