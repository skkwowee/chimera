"""Does losing one line after injury also remove competing threats?

Development only. Take a fresh Refuge injury with a clear static ray
just before contact and a clear smoke-adjusted shooter-to-victim ray
at impact. Require the original pair still active 32 ticks later in
preplant and a living teammate of the victim at impact. Look for cover
at this fixed landmark. Conditional on survival through 500 ms. Never
drop subsequent deaths or round ends. A repeat or different attack
means firearm damage in the next two seconds. Death is any recorded
death of the victim in this interval. Win is the injured side winning.

Fit controls for resources, aim and movement. Pair adds the shooter
line, other adds remaining attackers, full adds potential helper angles
on the shooter. Earlier freezes competing rays at impact, restricting to current survivors.
Fresh excludes any prior opposing firearm hit by a different attacker
between injury and landmark inclusive. First alerts in this subset use
the earliest crossing per round then highest probability. Lead time
counts from the forecast tick. No video, audio or communication measured.
Identified requires the most aligned currently open alternate line to
hit at the first alternate-hit tick (ties credited, lowest slot for
alignment ties). Counts are per episode, then averaged within each
round for outcome rates. Wrong picks
another living teammate if available. Score equally per round. Ray
estimates cannot establish perception, behavior or causal effects.
"""

import numpy as np
import pandas as pd
from crocoitefirenet16 import k
from crocoitescore16 import development, g, m
from johannsenitenet16 import forward
from refugefight16 import risk
from refugegrid16 import read
from refugeline16 import lines
from refugemodel16 import features


def prepare():
    z = read()
    f = lines()
    t = risk(z, f, 32)
    with np.load(m.OUT / "refugeally-local.npz") as c:
        q = np.arange(len(z["r"]))
        u = np.flatnonzero(z["off"] == 0)[0]
        live = z["x"][:, u, :, 5] > 0
        slots = np.arange(10)
        mates = (slots // 5 == z["j"][:, None] // 5) & (slots != z["j"][:, None])
        ok = live[q, z["i"]] & live[q, z["j"]] & (mates & live).any(1)
        for key in ["r", "tick", "i", "j"]:
            np.testing.assert_array_equal(z[key][ok], c[key])
        at = np.cumsum(ok) - 1
        valid = ok & (z["tick"] + 32 < z["plant"]) & c["clear"][at, 1, z["i"], z["j"]]
        use = valid[t["ix"]]
        ix = t["ix"][use]
        rays = c["clear"][at[ix]]
        angle = c["angle"][at[ix]]
    moves = features(z, f, t)["moves"][use]
    r = z["r"][ix]
    tick = z["tick"][ix]
    i = z["i"][ix]
    j = z["j"][ix]
    x = z["x"][ix, t["k"]]
    now = x[:, :, 5] > 0
    a = np.arange(len(r))
    foe = (slots // 5 != j[:, None] // 5) & now
    others = foe & (slots != i[:, None])
    peer = mates[ix] & now
    wrong = np.where(peer.any(1), peer.argmax(1), j)

    def sight(h, v):
        view = rays[a, h, :, v] & others
        near = np.exp(-angle[a, h, :, v] / 8) * view * (x[:, :, 14] <= 0)
        return np.c_[view.any(1), view.sum(1), near.max(1)]

    link = rays[a, 2, i, j]
    other = sight(2, j)
    assist = rays[a, 2, :, i] & peer
    body = f["body"][ix, t["k"]] == 0
    mid = f["forward"][ix, np.flatnonzero(z["off"] == 16)[0]] == 0
    pair = np.c_[moves, link, rays[a, 2, j, i], f["forward"][ix, t["k"]] / 4]
    extra = np.c_[pair, other]
    models = dict(
        moves=moves,
        pair=pair,
        other=extra,
        full=np.c_[extra, assist.sum(1), (np.exp(-angle[a, 2, :, i] / 8) * assist * (x[:, :, 14] <= 0)).max(1)],
        stale=np.c_[pair, sight(1, j)],
        wrong=np.c_[pair, sight(2, wrong)],
        path=np.c_[extra, mid, body, mid & body],
    )
    clock = k.events()
    death = forward(clock, (100 * r.astype(np.int64) + j) * 10**7 + tick + 32, "dead")
    stamps = (100 * r[:, None].astype(np.int64) + 10 * slots[None] + j[:, None]) * 10**7 + tick[:, None]
    prev = np.searchsorted(clock["pair"], stamps + 32, "right") - np.searchsorted(clock["pair"], stamps)
    fresh = ~((prev > 0) & (slots != i[:, None])).any(1)
    open_before = sight(1, j)[:, 0].astype(bool)
    angle_score = np.where(others & rays[a, 2, :, j], np.exp(-angle[a, 2, :, j] / 8) * (x[:, :, 14] <= 0), -1)
    rank = angle_score.argmax(1)
    lag = forward(clock, stamps + 32, "pair")
    lag[a, i] = 999
    np.testing.assert_array_equal(lag.min(1).clip(max=129), t["other"][use].clip(max=129))
    named = (lag[a, rank] <= 128) & (lag[a, rank] == lag.min(1)) & (angle_score.max(1) >= 0)
    d = development()[0]
    repeat = t["repeat"][use]
    second = t["other"][use]
    y = np.c_[repeat <= 128, second <= 128, death <= 128, d.win.to_numpy()[r] == (j < 5)].astype(float)
    return (
        d,
        r,
        tick,
        models,
        y,
        link,
        other[:, 0].astype(bool),
        body,
        mid,
        i,
        j,
        second,
        fresh,
        open_before,
        rank,
        named,
    )


def main():
    d, r, tick, models, y, link, other, body, mid, i, j, second, fresh, open_before, rank, named = prepare()
    ids, inv = np.unique(r, return_inverse=True)
    keys = ["repeat", "other_hit", "death", "win"]

    def reduce(v):
        scores = np.zeros((len(ids), len(keys)))
        np.add.at(scores, inv, v)
        return scores / np.bincount(inv)[:, None]

    fresh_ids, fresh_inv = np.unique(r[fresh], return_inverse=True)
    scale = np.bincount(fresh_inv)

    def subtotal(v):
        out = np.zeros((len(fresh_ids), len(keys)))
        np.add.at(out, fresh_inv, v[fresh])
        return out / scale[:, None]

    rows = []
    for group, mask in dict(
        all=r >= 0,
        open=link,
        clear_all=~link & ~other,
        clear_one=~link & other,
        body=~link & body,
        early=~link & mid,
        late=~link & ~mid,
        fresh_exposed=~link & other & fresh,
        fresh_clear=~link & ~other & fresh,
        new_line=~link & other & fresh & ~open_before,
    ).items():
        sums = reduce(y * mask[:, None])
        weights = reduce(mask[:, None])[:, 0]
        keep = weights > 0
        for name, avg in zip(keys, (sums[keep] / weights[keep, None]).mean(0), strict=True):
            rows.append(dict(panel="observed", scope=group, n=keep.sum(), events=mask.sum(), endpoint=name, one=avg))
        print(group, mask.sum(), keep.sum(), np.round((sums[keep] / weights[keep, None]).mean(0), 4), flush=True)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        losses = {}
        raw = {}
        for name, x in models.items():
            if split != "strict" and name not in ("moves", "pair", "other", "full"):
                continue
            pred = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(x, tr)
                coef = np.stack([m.logistic(train, target, penalty=60) for target in y[tr].T], 1)
                pred[te] = m.expit(st(x[te]) @ coef)
            raw[name] = (pred - y) ** 2
            losses[name] = reduce(raw[name])
            if name in ("other", "pair"):
                for scope, condition in dict(fresh=fresh, fresh_closed=fresh & ~link).items():
                    for cut in (0.25, 0.50, 0.65):
                        a = np.flatnonzero(condition & (pred[:, 1] >= cut))
                        a = a[np.lexsort((-pred[a, 1], tick[a], r[a]))]
                        a = a[np.unique(r[a], return_index=True)[1]]
                        hit = a[y[a, 1] > 0]
                        if not len(a):
                            continue
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope=scope,
                                design=name,
                                endpoint="other_hit",
                                cut=cut,
                                n=len(a),
                                hits=len(hit),
                                identified=named[hit].sum(),
                                eligible=len(np.unique(r[condition])),
                                one=pred[a, 1].mean(),
                                two=y[a, 1].mean(),
                                lead=np.median(second[hit]) / 64 if len(hit) else np.nan,
                            )
                        )
            if name == "other" and split == "strict":
                for yes in (True, False):
                    mask = (~link) & other & fresh & (y[:, 1] == yes)
                    a = np.flatnonzero(mask)
                    u = a[pred[a, 1].argmax()]
                    print(
                        d.iloc[r[u]].demo,
                        d.iloc[r[u]]["round"],
                        tick[u] + 32,
                        g.slot(i[u]),
                        g.slot(j[u]),
                        g.slot(rank[u]),
                        named[u],
                        pred[u, 1],
                        second[u],
                        y[u],
                        flush=True,
                    )
            print(split, name, np.round(losses[name].mean(0), 6), flush=True)
        for left, right in (
            ("moves", "pair"),
            ("pair", "other"),
            ("stale", "other"),
            ("wrong", "other"),
            ("other", "full"),
            ("other", "path"),
        ):
            if left in losses and right in losses:
                g.summarize(
                    rows,
                    d.iloc[ids].reset_index(drop=True),
                    "brier",
                    split,
                    "round",
                    left + "_vs_" + right,
                    keys,
                    losses[left],
                    losses[right],
                )
                g.summarize(
                    rows,
                    d.iloc[fresh_ids].reset_index(drop=True),
                    "brier",
                    split,
                    "fresh",
                    left + "_vs_" + right,
                    keys,
                    subtotal(raw[left]),
                    subtotal(raw[right]),
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitearcview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
