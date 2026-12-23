"""Crocoite Fire. How much does recent enemy pressure change win odds?

Development only. Use Crocoite's 1,584 post-kill clocks, its broader
6,936 pricing clocks before fold exclusions, and its exposed HP times
gear feature. Use its same casualty forecast and state recomputation.
Keep positions frozen while removing the modeled casualties. Recent
events are retained even when the original attacker later dies.

For each surviving slot, injury is exp(-ticks since opposing gun damage
taken / 12). Pressure is the largest incoming open-line aim times the
attacker's corresponding gun report recency. Stop the new history terms one tick before the miss to exclude
the triggering shot. The base and survival model still include the miss.
This endpoint was chosen after exploring the inclusive version here.
Compute side differences of sums, oriented toward the shooter. Geometry
does not show what players perceived. Effects are predictive only.

Inclusive includes miss-tick events. Past ends history 32 ticks earlier.
Old_injury and Old_shot delay one of the two histories. Team averages
shot recency over living teammates and Rotate rotates it among them.
Plain omits shot weights. Reverse scores the outgoing maximum. Hit
substitutes damage dealt for shots. Fast and Slow use 6 and 24 ticks
instead of 12. Actor_only masks all shooters except the miss actor.
Spare masks that actor. Frozen retains new terms across casualty states.
Fixed rotates shots under fitted Full coefficients. Wrong substitutes
different forecast casualties where possible. Delay and Chain perturb
only the survival model as in Crocoite. First keeps one miss per round.
First threshold crossing per round for alerts. Strict excludes both
teams, tournament and map. Teams allows same map. Maps excludes map.
Whole-series intervals condition on fixed predictions, no correction
for selection. Positive paired Brier differences favor second method.
"""

import crocoitevalue16 as co
import numpy as np
import pandas as pd
from crocoitevalue16 import ad, development, e, g, m, mi, p, py, ra, va, wu


def histories(base):
    clock = mi.r.f.k.events()
    now = (100 * base["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + base["t"][:, None]
    out = {}
    for name in ("take", "give", "shot"):
        ticks = clock[name]
        for lag in (0, 1, 16, 32):
            q = now - lag
            j = np.searchsorted(ticks, q, side="right") - 1
            age = np.where(j >= 0, q - ticks[j.clip(0)], 999).clip(0, 999)
            out[name + str(lag)] = age
    assert (out["shot0"][np.arange(len(now)), base["actor"]] == 0).all()
    return out


def forms(z, live, wide=True):
    base = co.forms(z, live, False)["full"]
    n = len(live)
    side = base[:, 0]
    actor = np.arange(10)[None, :] == z["actor"][:, None]
    t = np.arange(10)[None, :] < 5
    sign = side[:, None] * (2 * t - 1)

    def diff(v):
        return (v * sign * live).sum(1)

    def augment(*arr):
        return np.column_stack([base] + [diff(a) for a in arr])

    pair = live[:, :, None] & live[:, None, :]
    aim = z["line"][..., 1] * pair
    sight = z["line"][..., 0] * pair

    def pulse(name, lag=1, scale=12):
        return np.exp(-z[name + str(lag)] / scale)

    def incoming(v, lines=aim):
        return (lines * v[:, :, None]).max(1)

    injury = pulse("take")
    shot = pulse("shot")
    pressure = incoming(shot)
    full = augment(injury, pressure)
    if not wide:
        return dict(full=full)
    visible = sight.max(1)
    health = z["x"][:, :, 5] / 100
    gear = z["x"][:, :, 7] / 4500
    cost = health * gear
    shift = np.where(t, mi.l.rotate(live & t), mi.l.rotate(live & ~t))

    def rotate(v):
        q = np.take_along_axis(v, shift, 1)
        np.testing.assert_allclose(diff(q), diff(v), atol=1e-7)
        return q

    def avg(v):
        return ((v * live).reshape(n, 2, 5).sum(2) / live.reshape(n, 2, 5).sum(2).clip(1)).repeat(5, axis=1)

    return dict(
        base=base,
        full=full,
        injury=augment(injury),
        pressure=augment(pressure),
        weapon=augment(injury, shot),
        plain=augment(injury, aim.max(1)),
        line=augment(injury, incoming(shot, sight)),
        team=augment(injury, incoming(avg(shot))),
        rotate=augment(injury, incoming(rotate(shot))),
        reverse=augment(injury, (aim * shot[:, :, None]).max(2)),
        past=augment(pulse("take", 32), incoming(pulse("shot", 32))),
        old_injury=augment(pulse("take", 32), pressure),
        old_shot=augment(injury, incoming(pulse("shot", 32))),
        inclusive=augment(pulse("take", 0), incoming(pulse("shot", 0))),
        injury_now=augment(pulse("take", 0), pressure),
        shot_now=augment(injury, incoming(pulse("shot", 0))),
        unweighted=augment(injury, shot, aim.max(1)),
        interaction=augment(injury, shot, aim.max(1), pressure),
        fast=augment(pulse("take", scale=6), incoming(pulse("shot", scale=6))),
        slow=augment(pulse("take", scale=24), incoming(pulse("shot", scale=24))),
        hit=augment(injury, incoming(pulse("give"))),
        spare=augment(injury, incoming(shot * (~actor))),
        actor_only=augment(injury, incoming(shot * actor)),
        exposed=augment(injury * visible, pressure),
        product=augment(injury * cost, pressure * cost),
        weighted=augment(injury * visible * cost, pressure * cost),
        weighted_hp=augment(injury * health, pressure * health),
        cost_weight=augment(injury * gear, pressure * gear),
        stale=augment(injury * visible * cost, incoming(pulse("shot", 32)) * cost),
        split=augment(injury, pressure, injury * cost, pressure * cost),
        bare=base[:, :-1],
        no_exposure=full[:, list(range(base.shape[1] - 1)) + [-2, -1]],
    )


def profiles(sub, a, v, wide=True):
    bank = {}
    for toggle in ((), (a,), (v,), (a, v)):
        live = sub["active"].copy()
        for player in toggle:
            live[np.arange(len(live)), player] = False
        for k, data in forms(sub, live, wide).items():
            bank.setdefault(k, []).append(data)
    return {k: np.stack(v, 1) for k, v in bank.items()}


def designs(base, b):
    geo = py.geography(base)
    geo["past"] = py.r.poses(base)[1]
    y = geo["past"][:, :, :3]
    geo["prior"] = np.linalg.norm(y[:, None] - y[:, :, None], axis=3)
    x = geo["x"][:, :, :3]
    geo["straight"] = np.linalg.norm(x[:, None] - x[:, :, None], axis=3)
    geo.update(ra.fo.inventory(base))
    geo.update(ra.rays(base))
    geo.update(histories(base))
    models = forms(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = profiles(sub, b["actor"], b["priority"])
    for k, v in banks.items():
        np.testing.assert_allclose(models[k][i], v[:, 0])
    wrong = profiles(sub, *va.alternatives(sub, b)["wrong"], False)["full"]
    frozen = banks["full"].copy()
    frozen[:, :, -2:] = frozen[:, :1, -2:]
    return models, banks, dict(wrong=wrong, frozen=frozen, fixed=banks["rotate"]), sub


def report(rows, b, sub, split, pred, state, price):
    win = b["outcome"][:, 2]
    loss = {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}
    ids = np.arange(len(win))
    first = e.first(b, ids)
    print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
    if split == "strict":
        assert abs(loss["base"].mean() - 0.143232) < 1e-6
    for scope, idx in dict(all=ids, first=first).items():
        pairs = [(k, "full") for k in pred if k != "full"] + [
            ("unweighted", "interaction"),
            ("base", "injury"),
            ("base", "pressure"),
            ("base", "inclusive"),
            ("base", "hit"),
            ("base_direct", "full_direct"),
            ("base5", "full5"),
            ("base80", "full80"),
            ("local_fit_base", "local_fit"),
            ("outside_base", "outside"),
            ("first_train_base", "first_train"),
        ]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")

    if split == "strict":
        lead = wu.remaining(b)
        for key in ("base", "injury", "full"):
            v = pred[key]
            g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], win[:, None])
            for label, prob, truth in (("win", v, win), ("loss", 1 - v, 1 - win)):
                idx = e.first_crossing(b, prob, 0.8)
                correct = truth[idx] > 0
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="round",
                        design=key,
                        endpoint=label,
                        n=len(idx),
                        one=prob[idx].mean(),
                        two=correct.mean(),
                        hits=correct.sum(),
                        rounds=len(first),
                        median_s=np.median(lead[idx[correct]]),
                    )
                )
        delta = pred["full"] - pred["base"]
        for match in (True, False):
            q = first[(delta[first] * (2 * win[first] - 1) > 0) == match]
            j = q[np.argmax(np.abs(delta[q]))]
            r = b["frame"].iloc[j]
            live = sub["active"][j]
            print(
                "example",
                r.demo,
                r["round"],
                b["t"][j],
                g.slot(b["actor"][j]),
                g.slot(b["priority"][j]),
                pred["base"][j],
                pred["full"][j],
                win[j],
                lead[j],
                [(g.slot(u), int(sub["take1"][j, u]) + 1, int(sub["shot1"][j, u]) + 1) for u in np.flatnonzero(live)],
            )


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, probes, sub = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        results = co.fit(base, b, arms, w, extra, branch["full"], models, banks, probes, cv)
        report(rows, b, sub, split, *results)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefirevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
