"""Osier. Reconcile time and count forecasts without observing any future player.

For one side enumerate each casualty subset's independent probability.
Within a subset mark deaths early with the forecast early share. The
team count law conditional on every death being late uses the product
of individual late shares. Subtract to obtain the complementary mass
for at least one early death. Normalize the resulting two-team laws
within each of seven possible Meranti outcomes and replace their masses
with the seven held team probabilities. This enforces the team forecast.
It makes an independence approximation within each class.

Score this separately from matching only the four balance outcomes,
which leaves individual time shares unchanged. Inspect a frozen 50:50
blend of Wake and Osier slot death risks using Osier time shares, plus
separate controls. Strict only for Wake because the other split masks
differ. This follow-up was inspired by Wake mortality beating Nyssa
after matching the latter's balance. No training on held forecasts.
Win heads use Nyssa's training-only count and balance regressions.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from history16 import OUT, development
from irokobank16 import BANK
from merantibank16 import FILE
from merantivalue16 import predictors, prepare
from nyssaprice16 import CODE, COST, COUNT, MASK, A, B, reconcile, values
from osiernet16 import SPLITS, path
from rotateroute16 import bootstrap
from scipy.special import expit

EYE = np.eye(6)
PHASE = np.eye(7)[np.r_[CODE, np.where(CODE == 0, 0, CODE + 3)]]


def project(prob, live, total, early):
    n = len(live)
    p = (total.clip(1.0e-5, 1 - 1.0e-5) * live).reshape(-1, 5)
    e = early.clip(1.0e-4, 1 - 1.0e-4).reshape(-1, 5)

    def mass(odds):
        q = np.ones((len(p), 1))
        for col in odds.T:
            q = np.c_[q, q * col[:, None]]
        return q * np.prod(1 - p, axis=1, keepdims=True)

    odds = p / (1 - p)
    all_sets = mass(odds)
    late_sets = mass(odds * (1 - e))
    # Before minus after gives at least one early casualty.
    both = all_sets @ COUNT
    quiet = late_sets @ COUNT
    raw = both.reshape(n, 2, 6)
    late = quiet.reshape(n, 2, 6)
    before = raw[:, 0, A] * raw[:, 1, B]
    after = late[:, 0, A] * late[:, 1, B]
    cells = np.c_[np.maximum(before - after, 0), after]
    target = prob[:, :7] / prob[:, :7].sum(1, keepdims=True)
    scale = (target / (cells @ PHASE)) @ PHASE.T
    joint = scale * cells
    np.testing.assert_allclose(joint @ PHASE, target, atol=1e-7)
    first, second = np.split(scale, 2, axis=1)

    def weight(c, f):
        return np.stack([(c * f[:, 1, B]) @ EYE[A], (c * f[:, 0, A]) @ EYE[B]], 1).reshape(-1, 6)

    early_weight = (weight(first, raw) @ COUNT.T) * all_sets
    late_weight = (weight(second - first, late) @ COUNT.T) * late_sets
    # Any early death suffices for the first group. An all-late group
    # needs a correction to apply the second scale instead.
    deaths = (early_weight + late_weight) @ MASK
    rapid = (early_weight @ MASK) * e
    weights = joint[:, :36] + joint[:, 36:]
    np.testing.assert_allclose(deaths.reshape(n, 2, 5).sum(2), weights @ COST, atol=1.0e-7)
    assert (rapid <= deaths + 1.0e-6).all() and np.min(rapid) >= 0 and deaths.max() < 1.000001
    return dict(death=deaths.reshape(n, 10), snap=rapid.reshape(n, 10), weight=weights)


def methods(z, t, v, s):
    live = z["live"]
    actor = v[:, 77:87]
    ratio = 1 - v[:, 98:108] / actor.clip(min=1.0e-9)
    head = v[:, 108:128].reshape(-1, 10, 2)
    direct = head.sum(2)
    share = head[..., 0] / direct.clip(min=1.0e-9)

    def basic(total, early):
        w = reconcile(v, live, total)
        return dict(death=w["death"], snap=w["death"] * early, weight=w["weight"])

    result = dict(
        raw=dict(death=actor, snap=actor - v[:, 98:108]),
        balance=basic(actor, ratio),
        phase=project(v, live, actor, ratio),
        direct=project(v, live, direct, share),
    )
    if s == "strict":
        f = load("wakesite-strict-readout", z["r"], "fate")[0]
        wake = f[..., 0].astype(float) * live
        swap = np.take_along_axis(wake, t["peer"], 1)
        result.update(
            wake=project(v, live, wake, ratio),
            fixed=basic(wake, ratio),
            mix=project(v, live, (wake + actor) / 2, ratio),
            swapped=project(v, live, (swap + actor) / 2, ratio),
        )
    return result


def check():
    # Exhaustive three-state assignment for small teams, including
    # a last player on either side. Use deliberately incompatible
    # starting forecasts to test both timing and direction.
    rng = np.random.default_rng(16)
    for a, b in ((1, 1), (1, 3), (3, 1), (2, 3), (4, 4)):
        ids = np.r_[np.arange(a), 5 + np.arange(b)]
        state = np.indices([3] * len(ids)).reshape(len(ids), -1).T
        total = rng.uniform(0.06, 0.85, (1, 10))
        share = rng.uniform(0.05, 0.95, (1, 10))
        live = np.isin(np.arange(10), ids)[None]
        target = rng.dirichlet(np.ones(7))[None]
        out = project(target, live, total, share)
        p = total[0, ids]
        q = share[0, ids]
        mass = np.where(state == 0, 1 - p, np.where(state == 1, p * q, p * (1 - q))).prod(1)
        n = state > 0
        ct = n[:, a:].sum(1)
        t = n[:, :a].sum(1)
        count = t * 6 + ct
        cls = CODE[count] + 3 * ((~(state == 1).any(1)) & (count != 0))
        mass *= target[0, cls] / np.bincount(cls, mass)[cls]
        np.testing.assert_allclose(out["death"][0, ids], mass @ n, atol=1.0e-9)
        np.testing.assert_allclose(out["snap"][0, ids], mass @ (state == 1), atol=1.0e-9)
        np.testing.assert_allclose(out["weight"][0], np.bincount(count, mass, minlength=36), atol=1.0e-9)


def score(d, z, t, lag, s, rows):
    r = z["r"]
    live = z["live"]
    with np.load(path(s, "sequence")) as f:
        np.testing.assert_array_equal(r, f["r"])
        v = f["pred"].astype(float)
    m = methods(z, t, v, s)
    p = lag < 999
    costs = p.reshape(-1, 2, 5).sum(2)
    code = 6 * costs[:, 0] + costs[:, 1]
    power = t["kit"][:, :, 2].reshape(-1, 2, 5) * live.reshape(-1, 2, 5)
    power /= power.sum(2, keepdims=True).clip(min=0.5)
    lost = (power * p.reshape(-1, 2, 5)).sum(2)
    price, _ = values(d, z, predictors(z)["race"], code, lost, s)
    win = z["targets"]["win"]
    race = load(f"merantivalue-{s}", r, "win")[0]
    errors = dict(race=dict(win=(race - win) ** 2))
    errors["balance_win"] = dict(win=((m["phase"]["weight"] * expit(price["balance"])).sum(1) - win) ** 2)
    goals = dict(death=p, early=lag <= 64, late=(lag > 64) & p)
    for key, f in m.items():
        errors[key] = {}
        if "weight" in f:
            prob = (f["weight"] * expit(price["count"])).sum(1)
            errors[key]["win"] = (prob - win) ** 2
            errors[key]["count"] = ((f["weight"] - np.eye(36)[code]) ** 2).sum(1)
        u = dict(death=f["death"], early=f["snap"], late=f["death"] - f["snap"])
        for task, a in u.items():
            assert a.min() > -1.0e-6 and a.max() <= 1.00001
            err = (a - goals[task]) ** 2
            errors[key][task] = (err * live).sum(1) / live.sum(1)
            diff = np.bincount((a[live] * 10).astype(int).clip(0, 9), a[live] - goals[task][live])
            rows.append(
                dict(
                    split=s,
                    scope="cal",
                    model=key,
                    task=task,
                    n=live.sum(),
                    forecast=a[live].mean(),
                    rate=goals[task][live].mean(),
                    ece=abs(diff).sum() / live.sum(),
                )
            )
    if s == "strict":
        np.savez(
            OUT / "osierprice-local.npz",
            r=r,
            death=m["phase"]["death"],
            early=m["phase"]["snap"],
            mix=m["mix"]["death"],
            mix_early=m["mix"]["snap"],
            weights=m["phase"]["weight"],
        )
    groups = dict(
        all=np.arange(len(live)), multi=np.flatnonzero(live.reshape(-1, 2, 5).sum(2).min(1) > 1), first=z["g"]["first"]
    )
    for name, idx in groups.items():
        boot = bootstrap(d, r[idx])
        for ref, key in [
            ("raw", "phase"),
            ("direct", "phase"),
            ("balance", "phase"),
            ("race", "phase"),
            ("race", "balance_win"),
            ("balance_win", "phase"),
            ("phase", "wake"),
            ("phase", "mix"),
            ("fixed", "wake"),
            ("wake", "mix"),
            ("swapped", "mix"),
        ]:
            if key not in errors:
                continue
            for task, e in errors[ref].items():
                if task not in errors[key]:
                    continue
                a = e[idx]
                b = errors[key][task][idx]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(idx),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )


def main():
    check()
    d = development()[0]
    z = prepare(d)
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "peer", "kit")}
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        lag = f["lag"]
    np.testing.assert_array_equal(z["r"], t["r"])
    rows = []
    for s in SPLITS:
        score(d, z, t, lag, s, rows)
        print(s, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "osierprice.csv", index=False, float_format="%.9f")
    print(table.query("split=='strict' and scope=='all' and task=='late'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
