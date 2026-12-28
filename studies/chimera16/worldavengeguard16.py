"""Can another teammate cover a prospective trader? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldavengeapproach16 import OUT, compare, core, experiment, fit, run
from worldavengesurvival16 import targets


def threats(now, u, s, v, data, k, a, actor):
    ready = np.zeros((len(now), 10, 10, 2))
    ready[u, s, v] = data["flash"][:, :2]
    assert (ready >= 0).all() and (ready <= 1).all()
    players = np.arange(10)
    live = now[k, :, 5] > 0
    ally = players // 5 == a[:, None] // 5
    foe = live & ~ally & (players != actor[k, None])
    helper = live & ally & (players != a[:, None])
    incoming = ready[k, :, a] * foe[:, :, None]
    support = (ready[k] * helper[:, :, None, None]).max(1)
    covered = incoming * support
    assert (covered <= incoming).all()
    pos = now[k, :, :3].astype(float)
    pair = np.exp(-np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=3) / 650)
    from_trader = pair[np.arange(len(k)), a] * foe
    from_killer = pair[np.arange(len(k)), actor[k]] * foe
    backup = (pair * helper[:, :, None]).max(1)

    def summarize(x):
        return np.c_[x.max(1), x.sum(1)]

    return (
        summarize(from_trader),
        summarize(from_killer),
        summarize(from_trader * (1 - backup)),
        np.c_[np.ones(len(k)), now[k, a, 5] / 100, foe.sum(1), incoming.sum(1)],
        incoming.max(1),
        covered.sum(1),
        (incoming * (1 - support)).max(1),
    )


def study(
    rows,
    split,
    meta,
    g,
    use,
    k,
    sw,
    a,
    one,
    origin,
    before,
    after,
    base,
    offset,
    w,
    fold,
    idx,
    h,
    pool,
    truth,
    lead,
    hit,
    delay,
    risk,
    quiet,
    traded,
    lost,
    loss,
    prices,
    *,
    cache,
    args,
    calls,
    extension=None,
):
    now, u, s, v, who, _, down, _, data = cache["inputs"]
    actor = args[11]
    if "death" not in cache:
        cache["death"] = targets(args[19], who, lead)
    deaths, lag = cache["death"]
    np.testing.assert_array_equal(deaths, down)
    n = pool(np.ones(len(k)))
    opp = args[13].sum(1) - n
    clock = core()["clock"] + (args[20] + 16) / 64

    def mean(z):
        return np.column_stack([pool(x)[k] / n[k] for x in z.T])

    avg = mean(offset)
    curve = np.array([[1, -1], [-1, 3], [-1, -3], [1, 1]])[n[k].astype(int) - 1]
    roster = np.c_[base, avg, offset - avg, opp[k], clock[k] / 115, a < 5, curve]

    def rates(x):
        co = fit(x, truth, h, w[:, idx], True, pen=30)
        return np.exp((x * co[fold[k]]).sum(1))

    cache["guard_designs"] = base, roster
    raw = rates(base)
    den = pool(rates(roster))
    mass = den / (1 + den)
    p = mass[k] * raw / pool(raw)[k]
    event = pool(truth) > 0
    np.testing.assert_allclose(pool(p), mass)
    near, group, alone, orig, peak, cover, uncovered = threats(now, u, s, v, data, k, a, actor)
    np.testing.assert_array_equal(orig[:, 2], opp[k] - 1)
    obs = np.flatnonzero(truth)
    eligible = use & event
    possible = eligible & (n >= 2) & (opp >= 2)
    exposed = pool(truth * orig[:, 3]) > 0
    protected = pool(truth * cover[:, 0]) > 0
    feat = np.c_[orig, peak, n[k]]
    common = np.c_[feat, mean(cover)]
    designs = {
        "prior": orig[:, :1],
        "base": orig,
        "peak": feat,
        "average": common,
        "cover": np.c_[common, cover],
        "swap": np.c_[common, cover[sw]],
        "uncovered": np.c_[feat, uncovered],
        "raw": np.c_[orig, cover],
        "near": np.c_[orig, near],
        "nearSwap": np.c_[orig, near[sw]],
        "group": np.c_[orig, group],
        "distance": np.c_[orig, group, near],
        "isolated": np.c_[orig, group, near, alone],
        "isolatedSwap": np.c_[orig, group, near, alone[sw]],
    }
    tests = [
        ("base", "prior"),
        ("peak", "base"),
        ("average", "peak"),
        ("cover", "average"),
        ("cover", "swap"),
        ("cover", "base"),
        ("uncovered", "peak"),
        ("raw", "base"),
        ("near", "base"),
        ("near", "nearSwap"),
        ("group", "base"),
        ("distance", "group"),
        ("isolated", "distance"),
        ("isolated", "isolatedSwap"),
        ("isolated", "base"),
    ]
    cond = {}
    joint = {}
    winners = {}
    for name, x in designs.items():
        co = fit(x[obs], down[k[obs]], np.arange(len(obs)), w[:, k[obs]], True, pen=30)
        r = expit((x * co[fold[k]]).sum(1))
        if name == "base":
            np.testing.assert_allclose(r, risk, atol=1e-7)
        actual = pool(truth * r)
        cond[name] = ((actual - down) ** 2)[:, None]
        danger = pool(p * r)
        safe = mass - danger
        assert (safe >= 0).all()
        joint[name] = np.c_[
            (danger - down) ** 2,
            (safe - (event & ~down)) ** 2,
            (mass - event) ** 2,
            pool((p - truth) ** 2) + (mass - event) ** 2,
        ]
        winners[name] = loss(quiet + mass * (traded - quiet) + danger * (lost - traded))
        for cutoff in [0, 0.05, 0.1, 0.2]:
            sel = use & (danger >= cutoff)
            ok = sel & down
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    trades=eligible.sum(),
                    deaths=(eligible & down).sum(),
                    possible=possible.sum(),
                    exposed=(eligible & exposed).sum(),
                    covered=(eligible & protected).sum(),
                    covered_deaths=(eligible & protected & down).sum(),
                    changed=(use[k] & truth & (np.abs(cover - cover[sw]) > 1e-8).any(1)).sum(),
                    predicted_conditional=actual[eligible].sum(),
                    calls=sel.sum(),
                    correct=ok.sum(),
                    false=(sel & ~ok).sum(),
                    expected=danger[sel].sum(),
                    half=(ok & (lead + lag >= 0.75)).sum(),
                    second=(ok & (lead + lag >= 1.25)).sum(),
                )
            )
    for label, mask in [("observed", eligible), ("possible", possible)]:
        compare(rows, meta, g, mask, 16, "guard_" + label, split, cond, tests, ["death"])
    compare(rows, meta, g, use, 16, "guard_path", split, joint, tests, ["death", "surviving", "event", "player"])
    winners.update({j: prices[j] for j in ["direct", "state", "zero"]})
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "guard_price",
        split,
        winners,
        tests + [("cover", j) for j in ["direct", "state", "zero"]],
        ["winner"],
    )
    if extension is not None:
        extension(rows, split, meta, g, use, k, truth, who, lead, down, lag, args[19], designs, w, fold, pool, p, event)
    print(calls[-1], flush=True)


def wrapper(*args, cache, rows, calls, extension=None):
    experiment(
        *args,
        cache=cache,
        rows=rows,
        calls=[],
        extension=partial(study, cache=cache, args=args, calls=calls, extension=extension),
    )


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=calls), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeguard16_{key}.csv", index=False, float_format="%.10f")
