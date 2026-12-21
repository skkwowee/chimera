"""Teak. A fixed small group of ally responses following a gun injury.

Development only. Primary comparison fixed before scoring: strict equal
pause Brier for joint versus Sumacblend Average. The labels and series
overlap earlier studies. This is a prospective procedure on a previously
explored sample, with no independent confirmation or causal implication.

For each player in each *completed* round, find the first opposing gun
HP damage to any other ally. Require the player alive through that tick.
In ticks +1..64 through official end credit any gun discharge, any gun
HP dealt, gun HP/100 to a target already hurt by another ally earlier
that round, and gun HP/100 to any source of the index injury. A single hit
can satisfy both damage definitions. These events need not represent a
deliberate reply. First-tick ties retain all attackers. Neither direction
of time is inferred within a tick. All activity through each round end
can first be used in the next round. No future availability condition.

For each of these four features, average over the previous four completed
rounds in this demo and side block or all available if fewer. A player
without a response opportunity gets zero for that round. Compute T minus
CT, summing over players. Include the same contrasts after centering each
player within their side and weighting by that player's current freeze-end
equipment value. This gives one joint block of eight terms. Team uses only
the first four. Rotate moves equipment one slot within each side. Lag shifts
the historical window one round earlier and retains current equipment.

Fit linear ridge on the first available preplant pause per training round.
Use training means and standard deviations, an unpenalized intercept, a
penalty of 4 for resources, HP, roster size, score and recent results, and
625 for the eight additional features together (prior per coefficient
about .02 if residual SD is .5). Fit each control independently. No held
forecast is used for fitting or selection. Apply the difference in fitted
probabilities via 4p(1-p) at every pause and restrict to the feasible flow
bounds. With no earlier round in the window keep p unchanged. Direct
diagnoses the stand-alone ridge fit at the first pause only.

Review balances series, rounds and pauses. Positive gain lowers Brier.
Series intervals condition on the fitted forecasts, excluding estimation
uncertainty. Refits and secondary controls are overlapping diagnostics.
"""

import numpy as np
import pandas as pd
from beechstart16 import roster_history, team
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT, development
from larchearly16 import LINK
from order16 import weights
from reefgrid16 import read as roster
from sumacbuy16 import evaluate


def response(g):
    refs = development()[0].groupby(["series", "demo", "round"]).indices
    f = g["frame"].iloc[g["first"]]
    keys = f[["series", "demo", "round"]].itertuples(index=False, name=None)
    ids = pd.Index([min(refs[k]) for k in keys])
    assert ids.is_unique and len(ids) == len(refs)
    e = np.load(OUT / "popfire-local.npz")["events"]
    # Keep opposing firearm HP hits, all deaths and gun discharges.
    _, _, a, b, gun, code, hp = e.T
    hit = (code == 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (hp > 0)
    shot = (code == 2) & (gun == 1) & (a >= 0)
    e = e[hit | shot | (code == 1)]
    key, t, a, b, _, code, hp = e.T
    r = ids.get_indexer(key)
    assert (r >= 0).all()
    death = code == 1
    hit = code == 0
    shot = code == 2
    n = len(ids)
    end = np.full((n, 10), np.inf)
    np.minimum.at(end, (r[death], b[death]), t[death])
    np.testing.assert_array_equal(np.isfinite(end), g["log"][5])
    hurt = np.full((n, 10, 10), np.inf)
    np.minimum.at(hurt, (r[hit], b[hit], a[hit]), t[hit])
    side = np.arange(10) // 5
    ally = (side[:, None] == side) & ~np.eye(10, dtype=bool)
    # For each helper, opposing attacker and incident tick, exclude self.
    first = np.stack([hurt[:, others].min(1) for others in ally], axis=1)
    start = first.min(2)
    live = start < end
    data = np.zeros((n, 10, 4))
    idx = r, a
    time = t - start[idx]
    active = (time >= 1) & (time <= 64) & live[idx] & (t <= end[idx])
    fire = active & shot
    data[r[fire], a[fire], 0] = 1
    use = active & hit
    i, j, k = r[use], a[use], b[use]
    data[i, j, 1] = 1
    # Only HP dealt by a *different* ally strictly before this damage.
    shared = (ally[j] & (hurt[i, k] < t[use, None])).any(1)
    source = first[i, j, k] == start[i, j]
    np.add.at(data[:, :, 2], (i, j), hp[use] * shared / 100)
    np.add.at(data[:, :, 3], (i, j), hp[use] * source / 100)
    assert (data[~live] == 0).all()
    assert not ((data[:, :, 2:].sum(2) > 0) & (data[:, :, 1] == 0)).any()
    # Count opportunities already in a fight as a check on interpretation.
    prior = shot & (time >= -64) & (time < 0) & live[idx]
    engaged = np.zeros_like(live)
    engaged[r[prior], a[prior]] = True
    print(
        "rounds, eligible helpers, prior fire, fire, hurt, overlap, returned",
        n,
        live.sum(),
        engaged.sum(),
        *(data > 0).sum((0, 1)),
    )
    for tag, mask in (("prior_fire", engaged), ("quiet", live & ~engaged)):
        print(tag, mask.sum(), *(data[mask] > 0).sum(0))
    return data


def histories(g, data):
    i, j, keep, gap, *_ = g["log"]
    assert (g["orient"][i[keep], j[keep]] == 1).all()
    assert (gap > 0).all()
    cur = team(g["gear0"]) / 5000
    sets = {}
    for lag in (0, 1):
        mask = keep & (gap > lag) & (gap <= lag + 4)
        size = np.bincount(i[mask], minlength=len(data))
        prior = np.zeros_like(data)
        np.add.at(prior, i[mask], data[j[mask]])
        # Independently replay the chronology, never reading current events.
        for key in np.unique(g["code"]):
            history = []
            block = None
            where = np.flatnonzero(g["code"] == key)
            for index in where[np.argsort(g["rr"][where])]:
                if g["phase"][index] != block:
                    history = []
                    block = g["phase"][index]
                valid = history[: len(history) - lag] if len(history) >= lag else []
                valid = valid[-4:]
                assert len(valid) == size[index]
                assert np.max(abs(data[valid].sum(0) - prior[index])) < 1e-9
                history.append(index)
        v = (prior / size.clip(1)[:, None, None]).reshape(len(data), 2, 5, 4)
        raw = v.sum(2)
        contrast = raw[:, 0] - raw[:, 1]
        residual = v - v.mean(2, keepdims=True)
        for step in (0, 1):
            if step and lag:
                continue
            role = np.roll(cur, step, axis=2)
            personalized = (residual * role[:, :, :, None]).sum(2)
            x = np.c_[contrast, personalized[:, 0] - personalized[:, 1]]
            name = "lag" if lag else "rotate" if step else "joint"
            sets[name] = (x, size > 0)
        if not lag:
            sets["team"] = (contrast, size > 0)
    return sets


def controls(g):
    first = g["first"]
    i, j, keep, gap, _, died, *_ = g["log"]
    phase = g["rr"]
    y = g["y"][first]

    def sides(x):
        return team(x).sum(2)

    def recent(v):
        return np.column_stack([np.bincount(i, v[j] * (gap <= k) * keep, minlength=len(y)) for k in (1, 2, 4)])

    gear = sides(g["gear0"]) / 25000
    buy = gear[:, 0] - gear[:, 1]
    count = sides(g["live"][first])
    hp = sides(g["hp"][first]) / 500
    premium = sides(g["premium"])
    money = sides(g["cash"]) / 25000
    return np.c_[
        gear,
        buy**2,
        buy**3,
        team(g["gear0"]).std(2),
        premium,
        money,
        sides(g["freeze"][:, :, 12]),
        sides(g["freeze"][:, :, 10]),
        hp,
        count,
        g["lead"][first],
        phase,
        phase > 12,
        np.isin(phase, [1, 13]),
        g["critical"][first],
        recent(y - 0.5),
        recent(buy),
        recent(died[:, :5].sum(1) - died[:, 5:].sum(1)),
    ]


def predict(g, flags, sets):
    x = controls(g)
    first = g["first"]
    y = g["y"][first]
    series = g["frame"].series.to_numpy()[first]
    out = {name: np.full(len(first), np.nan) for name in ["base", *sets]}
    train, test = flags
    assert (test.sum(0) <= 1).all()
    for a, b in zip(train, test, strict=True):
        if not b.any():
            continue
        use = a[first]
        hold = b[first]
        assert np.array_equal(use[g["idx"]], a) and np.array_equal(hold[g["idx"]], b)
        assert not np.intersect1d(series[use], series[hold]).size
        assert not (a & b).any()
        for name, target in out.items():
            if name == "base":
                design = x
                active = hold
            else:
                v, available = sets[name]
                design = np.c_[x, v]
                target[hold] = out["base"][hold]
                active = hold & available
            fit = design[use]
            mean = fit.mean(0)
            scale = fit.std(0)
            scale[scale < 1.0e-8] = 1
            mat = (fit - mean) / scale
            reg = np.full(len(mean), 4.0)
            reg[x.shape[1] :] = 625.0
            intercept = y[use].mean()
            beta = np.linalg.solve(mat.T @ mat + np.diag(reg), mat.T @ (y[use] - intercept))
            target[active] = intercept + ((design[active] - mean) / scale) @ beta
    return out


def score(g, split, flags, history, rows):
    pred = predict(g, flags, history)
    ix = flags[1].any(0)
    first = g["first"]
    held = ix[first]
    frame = g["frame"].iloc[ix].reset_index(drop=True)
    rounds = g["frame"].iloc[first[held]].reset_index(drop=True)
    inv = g["idx"][ix]
    y = g["y"][ix]
    r = g["r"][ix]
    tests = [("base", k) for k in history] + [(k, "joint") for k in ("team", "rotate", "lag")]
    direct = {k: v[held].clip(0, 1) for k, v in pred.items()}
    assert all(np.isfinite(v).all() for v in direct.values())
    evaluate(
        rows, split, "round", "first", rounds, g["y"][first[held]], direct, tests, np.ones(held.sum()), task="direct"
    )
    tests = [("average" if k == "base" else k, q) for k, q in tests]
    for policy in ("clock", "review"):
        p = load(f"sumacblend-{split}-{policy}", r, "average")[0]
        flow = load(f"yarnflow-{split}-{policy}", r, "relay_none")[0] @ LINK
        bank = {"average": p}
        for name, (_, available) in history.items():
            delta = (pred[name] - pred["base"])[inv]
            value = np.clip(p + 4 * p * (1 - p) * delta, flow[:, 3], 1 - flow[:, 2])
            bank[name] = np.where(available[inv], value, p)
            assert np.isfinite(bank[name]).all()
        weight = weights(frame) if policy == "review" else np.ones(len(frame))
        evaluate(rows, split, policy, "all", frame, y, bank, tests, weight)
        # Require both current and delayed history windows to have data.
        common = history["lag"][1][inv]
        subset = frame.iloc[common]
        evaluate(
            rows,
            split,
            policy,
            "matched",
            subset,
            y[common],
            {k: v[common] for k, v in bank.items()},
            [("lag", "joint")],
            weights(subset) if policy == "review" else np.ones(len(subset)),
        )


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    g = roster_history(z)
    history = histories(g, response(g))
    rows = []
    for split, flags in z["flags"].items():
        score(g, split, flags, history, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "teakbuy.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
