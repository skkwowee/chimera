"""Crocoite. Does round value depend on which survivors are exposed?

Development spectator study on Raspite's post-kill misses. Forecast the
shooter's side winning on 1,584 clocks with a living teammate and an
opening from a priority rival. Price states on 6,936 broader misses
before fold exclusions. Average over Mimetite Light's forecast of joint
shooter and rival deaths within 64 ticks or round end. In each state
remove forecast casualties and recompute features, holding positions
and time frozen. This is a predictive approximation.

Base is Raspite Full. Use all ten slots. For each living player mark
an exposure if at least one living opponent has a clear eye to head
or body ray under Roselite's map and smoke approximation. Neither aim,
flashes, attention, penetration nor communication determines this flag.
Use pose HP and equipment value up to eight ticks old, updating deaths
through the clock. Full adds one shooter-side minus opponent-side
difference of sums over exposed survivors of (HP/100)*(gear/4500).
No causal claims or advice based on unseen players.

Count, Health and Equipment use just the indicated quantity. Separate
includes all three. Both includes Separate and the product. Injured
uses one minus health. Reserve uses unexposed survivors and Total all
survivors. Team replaces the product by its living team average. Means
uses the product of averages. Center uses deviation from Team. Split
permits separate weights for Team and Center. Rotate cycles products
among living teammates, preserving team sums and exposure totals.
Matched cycles in order of closest enemy distance on that side.
Wrong_hp and Wrong_cost rotate one factor only. Rotate_t and Rotate_ct
alter only that side. Side fits both exposure sums separately. High
uses Separate only if the smaller mean living gear value is at least
3000, recomputed in each state. Prior uses earlier pose HP and gear
where available with current exposures. Reverse requires an outgoing
ray instead. Soon projects openings at six horizons over a second from
prefix motion. Aim uses maximum incoming open-line aim score. Near
uses maximum exp(-distance/500) on incoming open lines. All are refits.

Direct skips survival averaging. Wrong changes removed identities to
alternatives where possible. Frozen holds the new input constant over
death states. Fixed rotates products under the fitted Full coefficients.
Swap exchanges the casualty roles. Delay uses older activity inputs in
survival. Chain drops first damage branches there. Local_fit prices on
the narrower sample. Outside prices on other clocks. First_train uses
first broad miss per round. Ridge 20 unless suffix 5 or 80.

Strict excludes both teams, tournament and map. Teams allows the map.
Maps excludes only the map. First keeps first eligible miss per round.
Mixed requires both exposed and unexposed survivors on at least one
side at that clock. Rich and Poor use the smaller living team average
gear value at forecast above or equal to 3000 and below 2000. Positive
Brier gain favors the second method. Whole-series intervals use 10,000
paired resamples with fixed predictions, no multiplicity adjustment.
Development pilots informed design. Alerts take first crossing per
round then highest probability. Median seconds to end on correct calls.
Replays selected after scoring.
"""

import numpy as np
import pandas as pd
import raspitevalue16 as ra
from raspitevalue16 import ad, development, e, g, m, mi, p, py, st, va, wu


def average_gear(live, gear):
    q = (gear * live * 4500).reshape(len(live), 2, 5).sum(2)
    return (q / live.reshape(len(live), 2, 5).sum(2).clip(1)).min(1)


def exposure(z, live):
    pair = live[:, :, None] & live[:, None, :]
    lines = z["line"][..., 0] * pair
    return lines.max(1)


def forms(z, live, wide=True):
    core = ra.forms(z, live, False)["full"]
    side = core[:, 0, None]
    x = z["x"]
    gear = x[:, :, 7] / 4500
    hp = x[:, :, 5] / 100
    slots = np.arange(10)[None, :]
    active = slots < 5
    pair = live[:, :, None] & live[:, None, :] & (active[:, :, None] != active[:, None, :])
    sign = 2 * active - 1

    def diff(values):
        return (values * sign * live).sum(1)

    visible = exposure(z, live)
    value = visible * gear * hp
    full = np.c_[core, side[:, 0] * diff(value)]
    if not wide:
        return dict(full=full)
    n = len(core)

    def team(v):
        q = (v * live).reshape(n, 2, 5).sum(2)
        count = live.reshape(n, 2, 5).sum(2).clip(1)
        return (q / count).repeat(5, axis=1)

    shift = np.where(active, mi.l.rotate(live & active), mi.l.rotate(live & ~active))

    def permute(v, ix=shift):
        swapped = np.take_along_axis(v, ix, axis=1)
        np.testing.assert_allclose(team(swapped), team(v), rtol=1.0e-6)
        return swapped

    distance = np.where(pair, z["straight"], np.inf).min(2)
    # Sort surviving teammates by proximity, cycle, undo sort.
    order = np.argsort(np.where(live, np.minimum(distance, 1.0e6), np.inf).reshape(n, 2, 5), axis=2, kind="stable")
    order = (order + np.array([0, 5])[None, :, None]).reshape(n, 10)
    in_order = np.take_along_axis(live, order, axis=1)
    cycle = np.where(active, mi.l.rotate(in_order & active), mi.l.rotate(in_order & ~active))
    matches = np.take_along_axis(np.take_along_axis(order, cycle, 1), order.argsort(axis=1), 1)
    product = gear * hp
    rotated = permute(product)
    center = visible * (product - team(product))
    mean = visible * team(product)
    np.testing.assert_allclose(diff(mean) + diff(center), diff(value), atol=1.0e-6)
    high = average_gear(live, gear)
    group = np.c_[diff(visible), diff(visible * gear), diff(visible * hp)]
    prior = z["past"]
    other = (z["line"][..., 0] * pair).max(2)
    soon = (z["soon"][..., 0] * pair).max(1)
    aim = (z["line"][..., 1] * pair).max(1)
    nearby = (np.exp(-z["straight"] / 500) * z["line"][..., 0] * pair).max(1)
    choices = dict(
        count=group[:, 0],
        equipment=group[:, 1],
        health=group[:, 2],
        separate=group,
        both=np.c_[group, diff(value)],
        injured=diff(visible * (1 - hp)),
        total=diff(product),
        reserve=diff((1 - visible) * product),
        team=diff(mean),
        means=diff(visible * team(hp) * team(gear)),
        center=diff(center),
        split=np.c_[diff(mean), diff(center)],
        rotate=diff(visible * rotated),
        matched=diff(visible * permute(product, matches)),
        wrong_hp=diff(visible * gear * permute(hp)),
        wrong_cost=diff(visible * hp * permute(gear)),
        rotate_t=diff(visible * np.where(active, rotated, product)),
        rotate_ct=diff(visible * np.where(active, product, rotated)),
        side=value.reshape(n, 2, 5).sum(2),
        high=group * (high >= 3000)[:, None],
        prior=diff(visible * (prior[:, :, 5] / 100) * (prior[:, :, 7] / 4500)),
        reverse=diff(other * product),
        soon=diff(soon * product),
        aim=diff(aim * product),
        near=diff(nearby * product),
    )
    return dict(base=core, full=full, **{key: np.c_[core, side * v.reshape(n, -1)] for key, v in choices.items()})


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
    for key, name in (("straight", "x"), ("prior", "past")):
        x = geo[name][:, :, :3]
        geo[key] = np.linalg.norm(x[:, None] - x[:, :, None], axis=3)
    geo.update(ra.fo.inventory(base))
    geo.update(ra.rays(base))
    for key in ("line", "soon"):
        assert not geo[key][:, :5, :5].any() and not geo[key][:, 5:, 5:].any()
    models = forms(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = profiles(sub, b["actor"], b["priority"])
    for k, v in banks.items():
        np.testing.assert_allclose(models[k][i], v[:, 0])
    alt = va.alternatives(sub, b)["wrong"]
    full = banks["full"]
    frozen = full.copy()
    frozen[:, :, -1:] = full[:, :1, -1:]
    wrong = profiles(sub, *alt, False)["full"]
    probes = dict(wrong=wrong, frozen=frozen, fixed=banks["rotate"])
    np.testing.assert_allclose(full[:, 0], wrong[:, 0])
    return models, banks, probes, sub


def fit(base, b, arms, w, extra, terms, models, banks, probes, cv):
    # Reuse Stolzite's training splits and survival controls. Its three
    # reference positions here represent Base, Team and Separate.
    names = {"base": "gear", "team": "armor", "separate": "spacing"}

    def align(bank):
        return {names.get(k, k): v for k, v in bank.items()}

    pred, state, price = st.fit(base, b, arms, w, extra, terms, align(models), align(banks), probes, cv)
    mapping = {v: k for k, v in names.items()}

    def restore(name):
        for src, dst in mapping.items():
            if name.startswith(src):
                return dst + name[len(src) :]
        return name.removesuffix("_gear") + "_base" if name.endswith("_gear") else name

    scored = {
        restore(k).replace("local", "local_fit") if k in ("local", "local_gear") else restore(k): v
        for k, v in pred.items()
    }
    assert len(scored) == len(pred)
    return scored, state, price


def replay(b, sub, pred, state, price, lead, j, tag):
    row = b["frame"].iloc[j]
    live = sub["active"]
    visible = exposure(sub, live)[j]
    info = [
        (g.slot(a), int(sub["x"][j, a, 5]), int(sub["x"][j, a, 7]), bool(visible[a])) for a in np.flatnonzero(live[j])
    ]
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "elapsed",
        round(float(sub["elapsed"][j]), 2),
        "remaining",
        round(float(lead[j]), 2),
        "slots",
        g.slot(b["actor"][j]),
        g.slot(b["priority"][j]),
        "slots health gear exposed",
        info,
        "outcome",
        b["outcome"][j],
        "state",
        np.round(state[j], 4),
        "prices",
        np.round(price[j], 4),
        "base team separate split rotate direct full",
        np.round([pred[k][j] for k in ("base", "team", "separate", "split", "rotate", "full_direct", "full")], 4),
        flush=True,
    )


def report(rows, b, sub, split, pred, state, price):
    win = b["outcome"][:, 2]
    loss = {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}
    ids = np.arange(len(win))
    first = e.first(b, ids)
    live = sub["active"]
    visible = exposure(sub, live)
    high = average_gear(live, sub["x"][:, :, 7] / 4500)
    exposed = visible.reshape(len(ids), 2, 5).sum(2)
    rosters = live.reshape(len(ids), 2, 5).sum(2)
    mixed = (exposed > 0) & (exposed < rosters)
    peer = mixed.any(1)
    rich = high >= 3000
    poor = high < 2000
    scopes = dict(
        all=ids,
        first=first,
        mixed=ids[peer],
        first_mixed=first[peer[first]],
        both=ids[mixed.all(1)],
        rich=ids[rich],
        poor=ids[poor],
    )
    if split == "strict":
        assert abs(loss["base"].mean() - 0.143900) < 1.0e-6
        assert abs(loss["full"].mean() - 0.143232) < 1.0e-6
        assert abs(loss["high"].mean() - 0.143161) < 1.0e-6
        scopes.update(
            t=ids[b["actor"] < 5],
            ct=ids[b["actor"] >= 5],
            repeat=np.setdiff1d(ids, first),
            uniform=ids[~peer],
            late=ids[sub["elapsed"] >= 60],
            middle=ids[~rich & ~poor],
            first_rich=first[rich[first]],
            first_poor=first[poor[first]],
            carrier=ids[(sub["carry0"] & live).any(1)],
            open=ids[visible.any(1)],
            closed=ids[~visible.any(1)],
        )
    for scope, idx in scopes.items():
        controls = (
            "base",
            "team",
            "center",
            "separate",
            "rotate",
            "matched",
            "wrong_hp",
            "wrong_cost",
            "prior",
            "high",
            "full_direct",
        )
        if scope in ("all", "first"):
            controls = [k for k in pred if k != "full"]
        pairs = [(k, "full") for k in controls] + [
            ("base", "team"),
            ("base", "separate"),
            ("base_direct", "full_direct"),
            ("team", "split"),
            ("base", "high"),
        ]
        if scope in ("all", "first", "mixed"):
            pairs += [
                ("base5", "full5"),
                ("base80", "full80"),
                ("base", "center"),
                ("base", "split"),
                ("base_direct", "base"),
                ("team_direct", "team"),
                ("separate_direct", "separate"),
            ]
            pairs += [(k + "_base", k) for k in ("local_fit", "outside", "first_train")]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
        if split == "strict":
            rows.append(
                dict(
                    panel="exposure",
                    split=split,
                    scope=scope,
                    design="full",
                    endpoint="win",
                    n=len(idx),
                    one=pred["full"][idx].mean(),
                    two=win[idx].mean(),
                    living=live[idx].sum(),
                    exposed=visible[idx].sum(),
                    mixed=peer[idx].sum(),
                    rich=rich[idx].sum(),
                    poor=poor[idx].sum(),
                    both=mixed[idx].all(1).sum(),
                )
            )
    print(split, {k: round(float(v.mean()), 6) for k, v in loss.items()}, flush=True)
    if split != "strict":
        return
    lead = wu.remaining(b)
    for key in ("base", "team", "separate", "full_direct", "full"):
        v = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], win[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001)):
            mask = (v >= lo) & (v < hi)
            if mask.any():
                rows.append(
                    dict(
                        panel="bin",
                        split=split,
                        scope="all",
                        design=key,
                        endpoint="win",
                        threshold=lo,
                        n=mask.sum(),
                        one=v[mask].mean(),
                        two=win[mask].mean(),
                    )
                )
        for tag, val, target in (("win", v, win), ("loss", 1 - v, 1 - win)):
            idx = e.first_crossing(b, val, 0.8)
            ok = target[idx] > 0
            if not len(idx):
                continue
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="round",
                    design=key,
                    endpoint=tag,
                    threshold=0.8,
                    n=len(idx),
                    one=val[idx].mean(),
                    two=ok.mean(),
                    count=ok.sum(),
                    rounds=len(first),
                    median_s=np.median(lead[idx[ok]]) if ok.any() else np.nan,
                )
            )
            if key == "full":
                for label, mask in (("hit", ok), ("miss", ~ok)):
                    q = idx[mask & peer[idx]]
                    if len(q):
                        delta = v - pred["base"]
                        j = q[np.argmax(delta[q] if tag == "win" else -delta[q])]
                        replay(b, sub, pred, state, price, lead, j, tag + " " + label)
    for key in ("base", "team", "wrong_cost", "rotate", "wrong_hp", "prior", "wrong", "full_direct"):
        diff = np.abs(pred[key] - pred["full"])
        rows.append(
            dict(
                panel="change",
                split=split,
                scope="all",
                design=key,
                endpoint="win",
                n=len(ids),
                one=diff.mean(),
                two=diff.max(),
                count=(diff >= 0.05).sum(),
            )
        )
    for key in ("base", "rotate", "wrong_hp"):
        idx = ids[peer]
        j = idx[np.argmax(np.abs(pred["full"][idx] - pred[key][idx]))]
        replay(b, sub, pred, state, price, lead, j, key + " largest change")


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, probes, sub = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        results = fit(base, b, arms, w, extra, branch["full"], models, banks, probes, cv)
        report(rows, b, sub, split, *results)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
