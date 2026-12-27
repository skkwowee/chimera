"""Compare kill-tick and +16 forecasts for the same future damage window. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worlddamagegate16 import OUT, causes, compare, core, development, run, sequence


def gap_events(tick, use):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    gap = np.zeros(len(tick), bool)
    for k in np.flatnonzero(use):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k]
        gap[k] = (
            (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (dt > 0) & (dt <= 16) & (gun == 1) & (kind == 0) & (hp > 0)
        ).any()
    return gap


def study(
    rows,
    split,
    meta,
    g,
    use,
    tick,
    u,
    s,
    v,
    first,
    death,
    z,
    w,
    fold,
    edge,
    attack,
    truth,
    train,
    h,
    ids,
    base,
    detail,
    prob,
    risk,
    pool,
    byplayer,
    player,
    lead,
    assess,
    losses,
    wins,
    early,
    cache,
    audit,
    scores,
):
    _, _, delay = causes(tick, u, s, v, first)
    code = 10 * np.minimum(s, v) + np.maximum(s, v)

    def grid(values):
        return np.bincount(100 * u + code, values, minlength=len(g) * 100).reshape(-1, 100)

    actual = grid(first)
    pred = grid(prob)
    when = np.bincount(u, delay, minlength=len(g)) / 64
    if early:
        cache[split] = (use.copy(), tick.copy(), g.copy(), actual, pred, when, gap_events(tick, use))
        return
    old, stamp, group, truth0, initial, time0, gap = cache[split]
    np.testing.assert_array_equal(stamp, tick)
    np.testing.assert_array_equal(group, g)
    assert (old[use]).all()
    np.testing.assert_array_equal(truth0[use], actual[use])
    np.testing.assert_array_equal(time0[use], when[use])

    def loss(p):
        e = p - actual
        return np.c_[(e**2).sum(1) + e.sum(1) ** 2, e.sum(1) ** 2]

    compare(
        scores,
        meta,
        g,
        use,
        16,
        "matched",
        split,
        {"early": loss(initial), "late": loss(pred)},
        [("early", "late")],
        ["pair", "event"],
    )
    for name, p, sel, seconds in [
        ("early_all", initial, old, time0 + 0.25),
        ("early", initial, use, when + 0.25),
        ("late", pred, use, when),
    ]:
        conf = p.max(1)
        correct = truth0[np.arange(len(g)), p.argmax(1)] > 0
        for cutoff in [0.25, 0.5, 0.7, 0.8, 0.9]:
            ix = np.flatnonzero(sel & (conf >= cutoff))
            ix = ix[np.argsort(tick[ix], kind="stable")]
            _, j = np.unique(g[ix], return_index=True)
            take = ix[j]
            ok = take[correct[take]]
            clean = ok[~gap[ok]]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    rounds=len(np.unique(g[sel])),
                    calls=len(take),
                    hits=len(ok),
                    errors=len(take) - len(ok),
                    expected=conf[take].sum(),
                    median_s=np.median(seconds[ok]) if len(ok) else np.nan,
                    half=(seconds[ok] >= 0.5).sum(),
                    clean=len(clean),
                    clean_half=(seconds[clean] >= 0.5).sum(),
                    gap_calls=gap[take].sum(),
                )
            )
    print(split, audit[-8], flush=True)


if __name__ == "__main__":
    audit = []
    scores = []
    cache = {}
    for early in [True, False]:
        callback = partial(study, early=early, cache=cache, audit=audit, scores=scores)
        run(
            partial(sequence, audit=[], calls=[], gate=callback),
            "worlddamageadvance16_" + str(int(early)),
            sequence=True,
            at_kill=early,
        )
    for k, data in [("calls", audit), ("scores", scores)]:
        pd.DataFrame(data).to_csv(OUT / f"worlddamageadvance16_{k}.csv", index=False, float_format="%.10f")
