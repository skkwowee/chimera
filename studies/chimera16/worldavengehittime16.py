"""Which half of the 32-tick hit history carries exposed-health information? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengeexposure16 import OUT, compare, experiment, exposure, run
from worldbroad16 import core, development


def hits(tick, u, s, v):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    dmg = np.zeros((len(tick), 10, 10, 2))
    for k in np.unique(u):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k]
        keep = (dt > -16) & (dt <= 16) & (a >= 0) & (b >= 0) & (gun == 1) & (kind == 0) & (hp > 0)
        np.add.at(dmg[k], (a[keep], b[keep], (dt[keep] > 0).astype(int)), hp[keep] / 100)
    return dmg[u, s, v], dmg[u, v, s]


def audit(
    rows, split, meta, g, use, mat, real, wrong, features, model, stock_only, *, tick, current, u, s, v, sign, total
):
    outgoing, incoming = hits(tick, u, s, v)
    np.testing.assert_allclose(outgoing.sum(1), mat[:, 13:15].sum(1))
    np.testing.assert_allclose(incoming.sum(1), mat[:, 15:17].sum(1))
    out = outgoing.sum(1) > 0
    back = incoming.sum(1) > 0
    pre, post = (outgoing + incoming > 0).T
    active = total(out) > 0
    cue = mat[:, 10]

    def compact(a):
        return features(a, real)[:, [0, 1, 2, 3, 6]]

    base = compact(cue)
    oldhp = current[u, v, 5].astype(float) / 100
    lost = oldhp - real[:, 0]
    assert (lost >= 0).all()
    multiplicity = np.bincount(10 * u + v)[10 * u + v]
    delta = np.c_[total(sign * lost / multiplicity), total(sign * (lost > 0) / multiplicity)]
    exposure_loss = total(sign * cue * lost)
    old = real.copy()
    old[:, 0] = oldhp
    stale = features(cue, old)[:, [0, 1, 2, 3, 6]]
    controls = np.c_[delta, total(sign * outgoing[:, 0]), total(sign * outgoing[:, 1])]
    for strength in (10, 30, 90):

        def score(a, pen=strength):
            return model(a, pen)(a)

        scores = {
            "stock": stock_only,
            "aligned": score(base),
            "noOutgoing": score(compact(cue * ~out)),
            "noIncoming": score(compact(cue * ~back)),
            "noPre": score(compact(cue * ~pre)),
            "noPost": score(compact(cue * ~post)),
            "noEither": score(compact(cue * ~(out | back))),
            "stale": score(stale),
            "loss": score(delta),
            "damage": score(controls),
            "controlled": score(np.c_[controls, base]),
            "team": score(np.c_[controls, base[:, :4]]),
            "lossAligned": score(np.c_[controls, base[:, :4], exposure_loss]),
        }
        tests = [
            ("aligned", key)
            for key in ["stock", "noOutgoing", "noIncoming", "noPre", "noPost", "noEither", "stale", "loss", "damage"]
        ] + [("controlled", key) for key in ["damage", "team", "lossAligned", "aligned"]]
        for name, sel in [("all", use), ("hit", use & active)]:
            compare(rows, meta, g, sel, 16, f"{name}{strength}", split, scores, tests, ["winner"])
    print(
        split,
        "before, after, both",
        *[sum(use & (total(a) > 0)) for a in [pre, post]],
        sum(use & (total(pre) > 0) & (total(post) > 0)),
        flush=True,
    )


def test(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    sign,
    now,
    target,
    fresh,
    mat,
    total,
    state,
    pen,
    value,
    loss,
    winners,
    *,
    current,
    tick,
    check=audit,
):
    exposure(
        rows,
        split,
        meta,
        g,
        use,
        u,
        s,
        v,
        sign,
        now,
        target,
        fresh,
        mat,
        total,
        state,
        pen,
        value,
        loss,
        winners,
        extension=partial(check, tick=tick, current=current, u=u, s=s, v=v, sign=sign, total=total),
    )


def wrapper(
    split,
    meta,
    g,
    mask,
    w,
    fold,
    clocks,
    h,
    row,
    p,
    q,
    actor,
    dead,
    after,
    current,
    role,
    designs,
    second,
    lookup,
    tick,
    *args,
    cache,
    check=audit,
    rows,
):
    experiment(
        split,
        meta,
        g,
        mask,
        w,
        fold,
        clocks,
        h,
        row,
        p,
        q,
        actor,
        dead,
        after,
        current,
        role,
        designs,
        second,
        lookup,
        tick,
        *args,
        cache=cache,
        rows=rows,
        audit=[],
        extension=partial(test, current=current, tick=tick, check=check),
    )


if __name__ == "__main__":
    rows = []
    run(partial(wrapper, cache={}, rows=rows), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengehittime16_scores.csv", index=False, float_format="%.10f")
