"""Ramsdellite. Can turning to the next opponent explain a change in round odds?

Development reanalysis of Hausmannite. At the first sampled 0..7 ticks
after a gun kill and 32 ticks later, compare two shooter poses with the
rivals, smoke and clocks held at the second reading. Eligibility needs
one open head, chest or shoulder line in either direction at either
pose. No outcome required. Other landmarks refit at 16 and 48 ticks on
their own currently active, preplant survivors, without requiring later
availability. Each uses an exact intermediate pose 8 or 16 ticks back.
Original kill +128 ticks or round end is the deadline for a further
opposing gun kill (double) or opposing gun death (lost) by the shooter.
Outcomes start strictly after each reading. Win is shooter's team win.

The earlier exploratory result is tested on the same development data.
The primary window retains the original models trained on all readings.
Also train on eligible opportunities alone. Ridge logistic regression
fit separately for each endpoint. Frozen includes current rival poses,
team resources, gun history, displacement and turn size, plus the
killer's old position and aim relative to current rivals. Current adds
their actual pose. Half uses an intermediate pose. Move updates only
position and stance. Turn updates only aim. Borrow restores position
and stance but applies a living teammate's turn where possible.
Stage marginalizes joint double and lost using a shared fitted odds
ratio and training-fitted victory prices conditional on both events.
Direct fits victory outright. All fitted scores are out of fold. Strict
holds out both teams, event, and map. Teams allows map. Maps excludes
map alone. Positive Brier differences favor the second model.

Firepower updates just the double forecast. Safety updates just lost.
Role combines Turn double and Move lost. Swap reverses their assignments.
Linked adds paired alignment, health, and lines to other active teammates.
Wrong borrows rival attributes from another rival with a line where
possible. The identity comparison contrasts two rivals in the same
scene. Matched controls have similar health, distance and opposite aim.
The paired round comparison contrasts rising versus falling held odds
after restoring the shooter pose, greedily pairing different rounds on
the same side within a demo without episode reuse. Match old chances,
health, nearest range and both teams' closest alignment. Also match
stride and turn magnitude in Movement. Quiet excludes any intervening
opposing gun HP for the killer. Strong requires 1.5 points each way.
Calibration compares first readings with a 2.5-point rise, fall or
neither. Alarms take first crossing of 55 percent per round. Lead in
seconds on hits. Examples selected after scoring. All intervals use
10,000 whole-series resamples with predictions and pairs fixed. Many
related tests on the same development data. No multiplicity correction.

All signals are spectator estimates. A line is not proof of perception.
Neither a selected action's causal benefit nor player intent is known.
"""

import numpy as np
import pandas as pd
from hausmannitecue16 import (
    OUT,
    SLOTS,
    cohort,
    degrees,
    expit,
    groups,
    history,
    logistic,
    prefix,
    signals,
    slot,
    summarize,
    window,
)
from pyrolusitecue16 import sight


def landmark(init, b, events, delay):
    middle = delay - (8 if delay == 16 else 16)
    off = b["off"]
    use = np.isin(off + middle, off) & np.isin(off + delay, off) & (off >= 0) & (off <= 64)
    a, j = np.where(use & (b["tick"][:, None] + off < b["plant"][:, None]) & (b["remaining"][:, None] > off))
    key = b["r"][a] * 10**7 + b["tick"][a] + off[j]
    values, index = np.unique(key, return_index=True)
    at = init["r"] * 10**7 + init["tick"]
    m = np.flatnonzero(np.isin(at, values))
    p = index[np.searchsorted(values, at[m])]
    i = a[p]
    clock = off[j[p], None] + np.array([0, middle, delay])
    take = np.searchsorted(off, clock)
    np.testing.assert_array_equal(off[take], clock)
    x = b["x"][i[:, None], take]
    np.testing.assert_array_equal(x[:, 0], init["x"][m, 0])
    valid = (clock[:, -1] < b["remaining"][i]) & (b["tick"][i] + clock[:, -1] < b["plant"][i])
    k = init["killer"][m]
    enemy = k[:, None] // 5 != SLOTS // 5
    live = x[:, -1, :, 5] > 0
    ok = valid & live[np.arange(len(k)), k] & (enemy & live).any(1)
    print("available,active,alive", len(k), valid.sum(), ok.sum(), flush=True)
    m = m[ok]
    z = {key: init[key][m] for key in ("killer", "victim", "tick", "r", "age")}
    z["tick"] = z["tick"] + delay
    z["frame"] = init["frame"].iloc[m].reset_index(drop=True)
    z["frame"]["seconds"] += delay / 64
    z["x"] = x[ok]
    z["previous"] = init["x"][m, 2]
    z["initial"] = init["seen"][m, 0]
    z["rivals"] = live[ok] & enemy[ok]
    z.update(prefix(events, z["r"], z["tick"]))
    index, ev = window(events, z["r"], z["tick"], 128 - delay)
    _, t, src, dst, gun, kind, _ = ev.T
    killer = z["killer"][index]
    out = src == killer
    facing = np.where(out, dst, src)
    lag = t - z["tick"][index]
    valid = (
        (out | (dst == killer))
        & (facing >= 0)
        & (facing // 5 != killer // 5)
        & (gun == 1)
        & (kind == 1)
        & (lag <= 128 - delay - z["age"][index])
    )
    labels = {}
    for task, mask in (("double", valid & out), ("lost", valid & ~out)):
        first = np.full(len(m), 999)
        np.minimum.at(first, index[mask], lag[mask])
        foe = np.full(len(m), -1)
        met = mask & (lag == first[index])
        foe[index[met]] = facing[met]
        z[task + "_lag"] = first
        z[task + "_foe"] = foe
        labels[task] = first < 999
    labels["win"] = z["frame"].win.to_numpy() == (z["killer"] < 5)
    base, variant = signals(z)
    forms = z["forms"]
    active = (forms["current"]["lines"] | forms["frozen"]["lines"]).any(1)
    now = np.flatnonzero(active)
    first = np.unique(z["r"][now], return_index=True)[1]
    z.update(active=active, now=now, first=first, delay=delay)
    if delay == 32:
        assert (len(m), len(now), len(first)) == (7646, 1379, 915)
    print("window", delay, len(m), len(now), len(first), flush=True)
    return z, base, variant, labels


def threats(z):
    # Distinguish rivals who can fight this shooter p from rivals
    # being engaged by another surviving teammate q.
    idx = z["now"]
    x = z["x"][idx, -1]
    live = x[:, :, 5] > 0
    p = z["killer"][idx]
    peer = live & (p[:, None] // 5 == SLOTS // 5) & (p[:, None] != SLOTS)
    f = z["forms"]["current"]
    outgoing = f["out"][idx]
    incoming = f["incoming"][idx]
    open_ = outgoing | incoming
    aim = np.exp(-f["own"][idx] / 10) * outgoing
    danger = np.exp(-f["rival"][idx] / 10) * incoming
    table = z["frame"].iloc[idx].reset_index(drop=True)
    seen = sight(dict(cur=x, live=live, frame=table))
    theta = degrees(x)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    beam = seen * np.exp(-theta / 10) * ready[:, :, None]
    friendly = (beam * peer[:, :, None]).max(1)
    occupied = (beam * peer[:, None]).max(2)
    # Candidate currently easiest to reach and candidate most closely
    # aligned on the killer can be different. Observe alternative risk.
    first = np.where(outgoing, f["own"][idx], 999).argmin(1)
    other = np.where(incoming, f["rival"][idx], 999).argmin(1)
    both = outgoing.any(1) & incoming.any(1)
    conflict = (first != other) & both
    flip = np.broadcast_to(SLOTS, open_.shape).copy()
    for shift in range(4, 0, -1):
        proxy = 5 * (SLOTS // 5) + (SLOTS + shift) % 5
        flip = np.where(open_ & open_[:, proxy], proxy, flip)
    np.testing.assert_array_equal(np.sort(flip, axis=1), np.broadcast_to(SLOTS, open_.shape))

    def combine(perm):
        def view(arr):
            return np.take_along_axis(arr, perm, axis=1)

        foe = view(danger)
        cover = view(friendly)
        busy = view(occupied)
        hp = view(x[:, :, 5] / 100)
        fit = view(ready)
        return np.column_stack(
            [
                v.max(1)
                for v in [
                    aim * foe,
                    aim * hp,
                    aim * fit,
                    foe * (1 - aim),
                    aim * (1 - foe),
                    aim * cover,
                    foe * cover,
                    aim * busy,
                    foe * busy,
                    foe * (1 - busy) * (1 - cover) * (1 - aim),
                    aim * (1 - hp) * fit,
                    foe * fit * (1 - aim),
                ]
            ]
        )

    z.update(aim=first, foe=other, both=both, conflict=conflict, many=open_.sum(1) > 1)
    return combine(np.broadcast_to(SLOTS, open_.shape)), combine(flip)


def fit(base, labels, variants, cv, mask):
    # Train on the supplied clock family. Score the same open-line rows.
    n = len(base)
    tasks = ("double", "lost", "win")
    y = np.column_stack([labels[k] for k in tasks])
    truth = np.eye(4)[y[:, 0].astype(int) + 2 * y[:, 1]]
    heads = {"frozen": np.full((n, 3), np.nan)}
    for name in variants:
        heads[name] = np.full((n, 3 if name == "current" else 2), np.nan)
    mixes = {"firepower": ("current", "frozen"), "safety": ("frozen", "current")}
    if "turn" in heads and "move" in heads:
        mixes.update(role=("turn", "move"), swap=("move", "turn"))
    stage = {name: np.full(n, np.nan) for name in (*heads, *mixes)}
    for tr, te in zip(*cv, strict=True):
        te = te & mask
        if not te.any():
            continue

        def scaled(a, tr=tr):
            ref = a[tr]
            return ((a - ref.mean(0)) / ref.std(0).clip(0.025)).clip(-5, 5)

        x = np.c_[np.ones(n), scaled(base)]
        train, test = x[tr], x[te]
        w = logistic(np.c_[train, 6 * truth[tr, 1:]], y[tr, 2], penalty=100)
        win = expit((test @ w[:-3])[:, None] + np.r_[0, 6 * w[-3:]])
        pair = logistic(np.c_[train, 6 * y[tr, 0]], y[tr, 1], penalty=100)
        ratio = np.exp(6 * pair[-1])
        for name, out in heads.items():
            a = x if name == "frozen" else np.c_[x, scaled(variants[name])]
            train, test = a[tr], a[te]
            for j in range(out.shape[1]):
                out[te, j] = expit(test @ logistic(train, y[tr, j], penalty=100))
        for name in stage:
            left, right = mixes.get(name, (name, name))
            d, h = heads[left][te, 0], heads[right][te, 1]
            q = 1 + (ratio - 1) * (d + h)
            cross = 2 * ratio * d * h / (q + np.sqrt(q * q - 4 * ratio * (ratio - 1) * d * h))
            joint = np.c_[1 - d - h + cross, d - cross, h - cross, cross]
            assert joint.min() > -1e-8
            stage[name][te] = (win * joint).sum(1)
    result = {}
    for name, head in heads.items():
        result[name] = np.c_[head[mask, :2], stage[name][mask]]
        if head.shape[1] == 3:
            result["direct_" + name] = head[mask]
    for name, (left, right) in mixes.items():
        result[name] = np.c_[heads[left][mask, 0], heads[right][mask, 1], stage[name][mask]]
    assert all(np.isfinite(v).all() for v in result.values())
    return result


KEYS = ("double", "lost", "win")


def eval_panel(z, y, p, rows, panel, split):
    n = len(y)
    frame = z["frame"].iloc[z["now"]]
    first = z["first"]
    groups = dict(all=np.arange(n), first=first)
    if split == "strict" and z["delay"] == 32:
        c = z["forms"]["current"]["lines"][z["now"]].any(1)
        f = z["forms"]["frozen"]["lines"][z["now"]].any(1)
        groups.update(
            repeat=np.setdiff1d(groups["all"], first),
            open=np.flatnonzero(c),
            quiet=np.flatnonzero(z["quiet"][z["now"]]),
            frozen=np.flatnonzero(f),
            many=np.flatnonzero(z["many"]),
            split=np.flatnonzero(z["conflict"]),
            single=np.flatnonzero(c & ~z["many"]),
        )
    loss = {k: (v - y) ** 2 for k, v in p.items()}
    for name, ids in groups.items():
        for key in p:
            if key == "current":
                continue
            if name not in ("all", "first") and key not in ("frozen", "direct_current", "linked"):
                continue
            if split != "strict" and key not in ("frozen", "direct_current", "linked"):
                continue
            labels = list(KEYS)
            a = loss[key][ids]
            b = loss["current"][ids]
            if (
                key.startswith("direct_")
                or key in ("role", "swap", "firepower", "safety")
                or name not in ("all", "first")
            ):
                labels = ["win"]
                a, b = a[:, 2:], b[:, 2:]
            summarize(rows, frame.iloc[ids], panel, split, name, key + "_vs_current", labels, a, b)
        if name in ("all", "first", "many") and "wrong" in p:
            summarize(
                rows,
                frame.iloc[ids],
                panel,
                split,
                name,
                "wrong_vs_linked",
                list(KEYS),
                loss["wrong"][ids],
                loss["linked"][ids],
            )
        if name in ("all", "first") and "role" in p:
            summarize(
                rows,
                frame.iloc[ids],
                panel,
                split,
                name,
                "swap_vs_role",
                ["win"],
                loss["swap"][ids, 2:],
                loss["role"][ids, 2:],
            )
    print("models", panel, split, {k: round(float(v[:, 2].mean()), 7) for k, v in loss.items()}, flush=True)


def identities(z, rows):
    # Hold the round, resources and shooter fixed. Compare a chosen
    # rival to the most similar available other rival on the same team.
    idx = z["now"]
    c = z["forms"]["current"]
    x = z["x"][idx, -1]
    frame = z["frame"].iloc[idx]
    row = np.arange(len(idx))
    for name, salient, lines, angle in (
        ("aim", z["aim"], c["out"][idx], c["rival"][idx]),
        ("threat", z["foe"], c["incoming"][idx], c["own"][idx]),
    ):
        quality = np.stack([x[:, :, 5] / 60, c["dist"][idx] / 600, angle.clip(max=70) / 40], 2)
        diff = quality - quality[row, salient, None]
        dist = (diff**2).sum(2)
        dist[row, salient] = np.inf
        other = np.where(lines, dist, np.inf).argmin(1)
        pick = np.flatnonzero(lines.sum(1) > 1)
        close = pick[(abs(diff[pick, other[pick]]) <= 1).all(1)]
        labels = np.c_[z["double_foe"][idx], z["lost_foe"][idx]]
        for scope, take in (("all", pick), ("matched", close)):
            summarize(
                rows,
                frame.iloc[take],
                "identity",
                "pooled",
                scope,
                name,
                ["double", "lost"],
                labels[take] == salient[take, None],
                labels[take] == other[take, None],
            )
    # Conflicting directions give the shooter's closest target and
    # the enemy with the best alignment on them, at the same clock.
    pick = np.flatnonzero(z["conflict"])
    summarize(
        rows,
        frame.iloc[pick],
        "identity",
        "pooled",
        "split",
        "aim_vs_threat",
        ["double", "lost"],
        labels[pick] == z["aim"][pick, None],
        labels[pick] == z["foe"][pick, None],
    )


def pairs(z, p, y, rows):
    # An opposite held update in a different round of the same demo.
    # Since folds split by demo, both forecasts omit both outcomes.
    idx = z["now"]
    frame = z["frame"].iloc[idx]
    r = z["r"][idx]
    side = z["killer"][idx] // 5
    demo = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    base = p["frozen"][:, 2]
    current = p["current"][:, 2]
    change = current - base
    k = z["killer"][idx]
    hp = z["x"][idx, -1, k, 5]
    prior = z["forms"]["frozen"]
    gap = np.where(z["rivals"][idx], prior["dist"][idx], 9999).min(1)
    prior_aim = np.where(z["rivals"][idx], prior["own"][idx], 180).min(1)
    prior_threat = np.where(z["rivals"][idx], prior["rival"][idx], 180).min(1)
    features = np.c_[base / 0.18, hp / 65, gap / 600, prior_aim.clip(max=70) / 45, prior_threat.clip(max=70) / 45]
    controls = np.c_[
        z["stride"][idx] / 80, z["turn"][idx].clip(max=90) / 70, z["quiet"][idx], prior["lines"][idx].sum(1)
    ]
    for scope in ("all", "first", "quiet", "strong", "movement"):
        use = np.ones(len(idx), bool)
        if scope == "first":
            use[:] = False
            use[z["first"]] = True
        if scope == "quiet":
            use &= z["quiet"][idx]
        limit = 0.015 if scope == "strong" else 0.0
        left = np.flatnonzero(use & (change > limit))
        right = np.flatnonzero(use & (change < -limit))
        a, b = np.where(
            (demo[left, None] == demo[right]) & (side[left, None] == side[right]) & (r[left, None] != r[right])
        )
        i, j = left[a], right[b]
        delta = features[i] - features[j]
        diff = controls[i] - controls[j]
        keep = (abs(delta) <= 1).all(1)
        if scope == "movement":
            keep &= (abs(diff[:, :2]) <= 0.5).all(1) & (diff[:, 2] == 0)
        score = (delta**2).sum(1) + 0.25 * (diff**2).sum(1)
        seen = set()
        picks = []
        for t in np.argsort(score, kind="stable"):
            if not keep[t] or i[t] in seen or j[t] in seen:
                continue
            picks.append(t)
            seen.update([i[t], j[t]])
        i, j = i[picks], j[picks]
        design = np.c_[y, base, current, y[:, 2] - base, y[:, 2] - current]
        summarize(
            rows,
            frame.iloc[i],
            "paired",
            "strict",
            scope,
            "up_vs_down",
            [*KEYS, "old_price", "new_price", "old_residual", "new_residual"],
            design[i],
            design[j],
        )
        if len(i):
            print("paired", scope, len(i), np.round((design[i] - design[j]).mean(0), 4), flush=True)


def calibration(z, y, p, rows):
    idx = z["now"]
    price = p["current"]
    old = p["frozen"]
    change = price[:, 2] - old[:, 2]
    first = z["first"]
    for mask, name in ((change >= 0.025, "rise"), (change <= -0.025, "fall"), (abs(change) < 0.025, "middle")):
        choose = first[mask[first]]
        if not len(choose):
            continue
        summarize(
            rows,
            z["frame"].iloc[idx[choose]],
            "calibration",
            "strict",
            "first",
            name,
            list(KEYS),
            price[choose],
            y[choose],
        )
        print(
            "calibration",
            name,
            len(choose),
            np.round([old[choose].mean(0), price[choose].mean(0), y[choose].mean(0)], 4),
            flush=True,
        )
    for m, name in enumerate(("double", "lost")):
        active = np.flatnonzero(price[:, m] >= 0.55)
        call = active[np.unique(z["r"][idx[active]], return_index=True)[1]]
        hit = call[y[call, m]]
        miss = call[~y[call, m]]
        lag = z[name + "_lag"][idx]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope="first",
                design="current",
                endpoint=name,
                n=len(call),
                hits=len(hit),
                rounds=len(first),
                one=price[call, m].mean(),
                two=y[call, m].mean(),
                lead_s=np.median(lag[hit]) / 64,
                lead32=(lag[hit] >= 32).sum(),
            )
        )
        print("alarm", name, len(call), len(hit), price[call, m].mean(), np.median(lag[hit]) / 64, flush=True)
        for pool in (hit, miss, hit[lag[hit] >= 32]):
            if not len(pool):
                continue
            j = pool[(price[pool, m] - old[pool, m]).argmax()]
            i = idx[j]
            frame = z["frame"].iloc[i]
            c = z["forms"]["current"]
            f = z["forms"]["frozen"]
            print(
                "example",
                name,
                frame.series,
                frame.demo,
                frame["round"],
                z["tick"][i],
                z["age"][i],
                "K V aim foe double lost",
                slot(z["killer"][i]),
                slot(z["victim"][i]),
                slot(z["aim"][j]) if c["out"][i].any() else "-",
                slot(z["foe"][j]) if c["incoming"][i].any() else "-",
                slot(z["double_foe"][i]),
                slot(z["lost_foe"][i]),
                "lines",
                f["lines"][i].sum(),
                c["lines"][i].sum(),
                "probs",
                np.round([old[j], price[j]], 4),
                "time",
                z["double_lag"][i],
                z["lost_lag"][i],
                "win",
                y[j, 2],
                flush=True,
            )


def run(d, z, base, v, y, rows):
    delay = z["delay"]
    idx = z["now"]
    active = z["active"]
    truth = np.column_stack([y[k][idx] for k in KEYS])
    forms = {key: v[key] for key in ("current", "move", "turn")}
    if delay == 32:
        aligned, wrong = threats(z)
        for key, val in (("linked", aligned), ("wrong", wrong)):
            add = np.zeros((len(active), val.shape[1]))
            add[idx] = val
            forms[key] = np.c_[v["current"], add]
        forms.update(half=v["half"], borrow=v["borrow"])
    for key, cv in groups(d, z):
        if key != "strict" and delay != 32:
            break
        sub = forms if key == "strict" else {"current": v["current"]}
        p = fit(base, y, sub, cv, active)
        eval_panel(z, truth, p, rows, f"all{delay}", key)
        if key == "strict" and delay == 32:
            assert abs(((p["frozen"][:, 2] - truth[:, 2]) ** 2).mean() - 0.15390367) < 1e-7
            assert abs(((p["current"][:, 2] - truth[:, 2]) ** 2).mean() - 0.15283952) < 1e-7
            identities(z, rows)
            pairs(z, p, truth, rows)
            calibration(z, truth, p, rows)
            only = tuple(g[:, idx] for g in cv)
            g = fit(
                base[idx],
                {k: a[idx] for k, a in y.items()},
                {"current": v["current"][idx]},
                only,
                np.ones(len(idx), bool),
            )
            eval_panel(z, truth, g, rows, "open32", key)
            for name, subset in (("all", np.arange(len(idx))), ("first", z["first"])):
                summarize(
                    rows,
                    z["frame"].iloc[idx[subset]],
                    "refit",
                    "strict",
                    name,
                    "open_vs_all",
                    list(KEYS),
                    (g["current"][subset] - truth[subset]) ** 2,
                    (p["current"][subset] - truth[subset]) ** 2,
                )


def main():
    d, init, _, _ = cohort()
    b = history()
    with np.load(OUT / "popfire-local.npz") as file:
        events = file["events"]
    rows = []
    for delay in (32, 16, 48):
        z, base, v, y = landmark(init, b, events, delay)
        run(d, z, base, v, y, rows)
    pd.DataFrame(rows).to_csv(OUT / "ramsdellitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
