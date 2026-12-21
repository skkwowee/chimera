"""Do individual survival forecasts improve T round probabilities at impact?

Build a common state estimate from regular training clocks. At injury
update using equipment, health, pressure on sites, number alive, tactical
context and detailed contact geometry. Direct pools the same individual
predictors by side. The branching regressions add realized deaths in
training only. Evaluate by summing over all 1024 death sets with held
individual risks from deltarisk16. Conditional independence is a testable
approximation and allows rare impossible double wipes. Models price losses
by team, current resources, roles and situation. Rotate predicted risks
within each team at fixed casualty counts to test identity. No future
carrier, future positions or results in inputs. Branch value differences
are observational. Development only. Intervals resample series holding
predictions fixed. The primary weight is equal series, rounds, injuries.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from deltarisk16 import SPLITS, design, labels
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from inletrole16 import common, fit, intercept
from leanwarn16 import first
from order16 import weights
from scipy.special import expit
from tidehelp16 import pressure
from volleyfirst16 import folds


def path(split):
    return OUT / f"deltavalue-{split}-local.npz"


def context(d, h, z):
    r = z["r"]
    meta = pd.get_dummies(d["map"]).to_numpy(float)

    def core(x, time, arena):
        m = len(x)
        # Same roster and economy definition on both grids. Keep the
        # shared part only. No exact C4 token on the injury grid.
        a, k = common(x, time, np.zeros((m, 2, 10)), np.zeros((m, 10)), arena)
        return a[:, :k]

    raw = core(h[:, -1], d.seconds.to_numpy(), meta)
    clock = (z["tick"] - z["start"]) / 64
    x = z["x"][:, -1]
    live = z["live"]
    here = core(x, clock, meta[r])
    site = pressure(d, r, x)
    geo = np.c_[site, site * np.exp((clock.clip(max=115) - 115) / 20)[:, None]]
    blocks, _ = design(z)

    def pool(names):
        v = np.column_stack([blocks[name] for name in names.split()])
        vals = np.zeros((*live.shape, v.shape[1]))
        vals[live] = v
        return vals[:, :5].sum(1) - vals[:, 5:].sum(1)

    return raw, here, geo, pool("base"), pool("pose advance action cover reaction")


def payoff(z):
    # Positive inputs represent losing CT players.
    live = z["live"]
    slot = np.arange(10)[None]
    sign = 2 * (slot // 5) - 1
    x = z["x"][:, -1]
    hp = x[:, :, 5] / 100
    gun = x[:, :, 7] / 5000
    side = live.reshape(-1, 2, 5).sum(2)
    spread = (side[:, 0] - side[:, 1])[:, None]
    low = 1 / side.sum(1)[:, None]

    def centered(t):
        avg = (t * live).reshape(-1, 2, 5).sum(2) / side.clip(min=1)
        return t - avg[:, slot[0] // 5]

    term = [
        3 * sign,
        1,
        5 * sign * low,
        0.5 * spread,
        3 * sign * centered(hp),
        2 * sign * centered(gun),
        sign * (slot == z["i"][:, None]),
        sign * (slot == z["j"][:, None]),
        sign * (slot == z["chosen"][:, None]),
    ]
    return np.stack(np.broadcast_arrays(live, *term)[1:], axis=2) * live[:, :, None]


def integrate(start, cost, pred):
    # Sum the 32-by-32 exact table per injury. Avoid storing the table
    # across folds. A live-slot permutation must preserve count masses.
    bits = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(float)
    left = cost[:, :5] @ bits.T
    right = cost[:, 5:] @ bits.T
    table = expit(start[:, None, None] + left[:, :, None] + right[:, None, :])

    def mass(p):
        m = np.ones((len(p), 1))
        for v in p.T:
            m = np.c_[m * (1 - v[:, None]), m * v[:, None]]
        np.testing.assert_allclose(m.sum(1), 1, atol=1e-6)
        return m

    return {name: np.einsum("ni,nij,nj->n", mass(p[:, :5]), table, mass(p[:, 5:])) for name, p in pred.items()}


def build(split):
    d, h = development()[:2]
    z = read()
    raw, here, geo, vital, pressure_terms = context(d, h, z)
    r = z["r"]
    y = d.win.to_numpy(float)
    win = y[r]
    terms = payoff(z)
    obs = labels(z)
    peer = rotate(z["live"])
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    idx = np.cumsum(use) - 1
    with np.load(OUT / f"deltarisk-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r[use])
        np.testing.assert_array_equal(f["tick"], z["tick"][use])
        risks = {
            k: f[k].astype(float)
            for k in ("base", "pose", "advance", "reverse", "rotate", "cover", "reaction", "shuffle")
        }
    out = {}
    seen = np.zeros(len(r), int)
    for step, (aa, bb) in enumerate(groups):
        a, b = aa[r], bb[r]
        if not b.any():
            continue
        seen[b] += 1
        loc = idx[b]
        train = raw[aa]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        beta = fit(intercept((train - mu) / sd), y[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ beta

        def std(x, a=a):
            t = x[a]
            return ((x - t.mean(0)) / t.std(0).clip(0.06)).clip(-5, 5)

        def save(name, value, loc=loc):
            out.setdefault(name, np.full(use.sum(), np.nan))[loc] = value

        save("transfer", expit(prior[b]))
        state = intercept(np.c_[prior, 0.45 * std(here), 0.55 * std(geo)])
        base = np.c_[state, 0.35 * std(vital)]
        direct = np.c_[base, 0.20 * std(pressure_terms)]
        for k, x in [("state", state), ("base", base), ("direct", direct)]:
            save(k, expit(prior[b] + x[b] @ fit(x[a], win[a], 140, prior[a])))
        for horizon, col in [(2, 0), (5, 4)]:
            p = {k: v[loc, :, col] for k, v in risks.items()}
            p["peer"] = np.take_along_axis(p["cover"], peer[b], axis=1)
            # Evaluate the same conditional surface with different
            # probability models. Count model omits personal terms.
            for name, x, width in [("count", direct, 4), ("personal", direct, 9), ("simple", base, 9)]:
                prefix = f"{name}{horizon}_"
                extra = (terms[a, :, :width] * obs[a, :, col, None]).sum(1)
                co = fit(np.c_[x[a], extra], win[a], 140, prior[a])
                mark = prior[b] + x[b] @ co[:-width]
                cost = terms[b, :, :width] @ co[-width:]
                choices = p if name == "personal" else {"cover": p["cover"]}
                for head, value in integrate(mark, cost, choices).items():
                    save(prefix + head, value)
                if name == "personal":
                    save(prefix + "mean", expit(mark + (cost * p["cover"]).sum(1)))
        if step % 20 == 0:
            print(split, step, flush=True)
    np.testing.assert_array_equal(seen, use)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(path(split), r=r[use], tick=z["tick"][use], **out)


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            out = dict(f)
        r = out.pop("r")
        tick = out.pop("tick")
        idx = first(r >= 0, r, tick)
        for scope, sel in [("rounds", np.arange(len(r))), ("first", idx), ("clocks", np.arange(len(r)))]:
            if split != "strict" and scope != "rounds":
                continue
            sub = d.iloc[r[sel]]
            w = weights(sub) if scope == "rounds" else np.full(len(sub), 1 / len(sub))
            loss = {k: (v[sel] - sub.win.to_numpy(float)) ** 2 for k, v in out.items()}
            pairs = [("transfer", "state"), ("state", "base"), ("base", "direct")]
            for h in [2, 5]:
                target = f"personal{h}_cover"
                pairs.extend(
                    [
                        ("base", f"simple{h}_cover"),
                        ("direct", f"simple{h}_cover"),
                        ("direct", target),
                        (f"count{h}_cover", target),
                        (f"simple{h}_cover", target),
                    ]
                )
                pairs.extend(
                    [
                        (f"personal{h}_" + key, target)
                        for key in [
                            "base",
                            "rotate",
                            "reverse",
                            "pose",
                            "advance",
                            "peer",
                            "reaction",
                            "shuffle",
                            "mean",
                        ]
                    ]
                )
            for ref, name in pairs:
                gain = loss[ref] - loss[name]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=ref,
                        model=name,
                        n=len(sub),
                        base=w @ loss[ref],
                        score=w @ loss[name],
                        gain=w @ gain,
                        **compare(sub, gain, w),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "deltavalue.csv", index=False, float_format="%.9f")
    print(
        tab.loc[
            (tab.split == "strict") & (tab.scope == "rounds"),
            ["ref", "model", "base", "score", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    arg = parser.parse_args()
    if not arg.score:
        for split in [arg.split] if arg.split else SPLITS:
            build(split)
    if not arg.split:
        score()
