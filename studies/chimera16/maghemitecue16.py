"""Maghemite. Whose fight matters after the first kill?

Development only, retaining Ramsdellite's three post-kill landmarks.
All eligibility and inputs use the clock at the landmark or earlier.
The main score concerns a line to the killer in either direction, at
either the killer's old or current pose with rivals and smoke fixed now.
Repeat with only the first such clock per round, then all and blocked.
Clocks are 16, 32 or 48 ticks past the initial reading (zero to seven
ticks after the first kill). Refit independently within each cohort.
All events occur strictly after the landmark and stop by round end or
128 ticks from the original kill, even if a plant or another fight
intervenes. Overlap across samples. No perception, advice or causality.

Compare Ramsdellite's killer-only joint law (another gun kill, gun
death) with a law over four outcomes. Two new indicators are whether
any other ally gun-kills a rival and whether any other ally is gun-killed
by a rival. Each is binary even when more events occur. Condition on
both killer outcomes, then on the first ally indicator for the last.
No ally can kill the only living rival if the killer already does.
With no other allies both indicators are zero. Fit conditional round odds
using training labels only and integrate over all 16 possibilities for
held clocks. The extended win model also uses minimum implied casualties
to estimate shifts in numerical advantage. Only Oracle uses realized
held events. The same price model is used for every extended variant.
Direct fits round outcomes without these intermediate labels. Direct_all
adds peer geometry. Direct_shape also adds numerical advantage before
future casualties and reduces the weight of added features. Flat keeps
the new four outcomes but omits the implied state thresholds.

Move uses updated position and stance with the initial reticle. Turn
updates only reticle. Role uses Turn for a further kill and Move for
gun death. Swap reverses these. Current restores both. Peer features
measure lines, aim, gun readiness and firing between other allies and
rivals, including rival attention shared with the shooter. Old uses
initial headings through present geometry. Wrong borrows headings from
another live player on each side where possible, excluding the shooter.
Geometry approximates cover through static walls and smoke. Include
current resources, event history, displacement and turn magnitude in
every model, even Frozen.

All training uses pooled ridge logistic regression. Strict leaves out
both teams, event and map. Teams allows map. Maps holds out map alone.
Positive Brier differences favor the second model. Intervals use 10,000
series resamples of fixed forecasts, without multiplicity adjustment.
First alarm per round, with lead in seconds on hits. Selected examples.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from ramsdellitecue16 import (
    OUT,
    SLOTS,
    cohort,
    degrees,
    expit,
    groups,
    history,
    landmark,
    logistic,
    sight,
    slot,
    summarize,
    window,
)


def partners(z, e, y):
    # The new labels partition all remaining opposing gun kills by
    # whether they involve the original shooter. Never gate on survival.
    now = z["x"][:, -1]
    k = z["killer"]
    live = now[:, :, 5] > 0
    peers = live & ~z["rivals"] & (k[:, None] != SLOTS)
    z["allies"] = peers.sum(1)
    z["enemies"] = z["rivals"].sum(1)
    i, ev = window(e, z["r"], z["tick"], 128 - z["delay"])
    _, t, src, dst, gun, kind, _ = ev.T
    dt = t - z["tick"][i]
    valid = (
        (src >= 0)
        & (dst >= 0)
        & (src // 5 != dst // 5)
        & (gun == 1)
        & (kind == 1)
        & (dt <= 128 - z["delay"] - z["age"][i])
    )
    same = src // 5 == k[i] // 5
    other = valid & (src != k[i]) & (dst != k[i])
    for key, ok in (("ally", other & same), ("fall", other & ~same)):
        first = np.full(len(k), 999)
        np.minimum.at(first, i[ok], dt[ok])
        flag = ok & (dt == first[i])
        pair = np.full((len(k), 2), -1)
        pair[i[flag]] = np.c_[src[flag], dst[flag]]
        y[key] = first < 999
        z[key + "_lag"] = first
        z[key + "_pair"] = pair
    assert (z["allies"][y["ally"] | y["fall"]] > 0).all()
    assert (z["enemies"][y["ally"] & y["double"]] >= 2).all()
    return peers


def geometry(z, peers):
    old, _, x = z["x"].transpose(1, 0, 2, 3)
    live = x[:, :, 5] > 0
    seen = sight(dict(cur=x, live=live, frame=z["frame"]))
    rival = z["rivals"]
    on = peers[:, :, None] & rival[:, None, :]
    forward = seen & on
    back = seen.swapaxes(1, 2) & on
    distance = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-distance / 600)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    fire = np.exp(-z["activity"][:, :, 0] / 16)
    hp = x[:, :, 5] / 100
    c = z["forms"]["current"]
    our = np.exp(-c["own"] / 12) * c["out"]
    their = np.exp(-c["rival"] / 12) * c["incoming"]
    row = np.arange(len(x))
    switched = rotate(peers | rival)
    z["engaged"] = (forward | back).any((1, 2))
    z["shared"] = (c["lines"] & (forward | back).any(1)).any(1)
    z["many"] = c["lines"].sum(1) > 1

    def pack(tag):
        angle = x.copy()
        if tag == "old":
            angle[:, :, 3:5] = old[:, :, 3:5]
        if tag == "wrong":
            angle[:, :, 3:5] = x[row[:, None], switched, 3:5]
        err = degrees(angle)
        aim = np.exp(-err / 12)
        attack = forward * aim
        risk = back * aim.swapaxes(1, 2)
        if tag == "live":
            z["attack"] = attack
            z["risk"] = risk

        def pool(v):
            return v.max((1, 2))

        values = []
        for view, direct, inverse, actor, boost, weak in (
            (forward, attack, risk, ready[:, :, None], fire[:, :, None], 1 - hp[:, None, :]),
            (back, risk, attack, ready[:, None, :], fire[:, None, :], 1 - hp[:, :, None]),
        ):
            values += [
                view.sum((1, 2)),
                pool(near * view),
                pool(direct),
                pool(direct * actor),
                pool(direct * boost),
                pool(direct * weak),
                pool(direct * (1 - inverse)),
            ]
        values.extend(
            [
                pool(attack * their[:, None, :]),
                pool(attack * our[:, None, :]),
                pool(risk * their[:, None, :]),
                pool(risk * our[:, None, :]),
                pool(attack * their[:, None, :] * (1 - risk)),
                pool(risk * (1 - their[:, None, :]) * (1 - our[:, None, :])),
            ]
        )
        return np.column_stack(values)

    tags = ("live", "wrong", "old") if z["delay"] == 32 else ("live",)
    features = {name: pack(name) for name in tags}
    print("opportunities", z["engaged"][z["now"]].sum(), z["shared"][z["now"]].sum(), flush=True)
    return features


def joint(a, b, ratio):
    q = 1 + (ratio - 1) * (a + b)
    both = 2 * ratio * a * b / (q + np.sqrt(q * q - 4 * ratio * (ratio - 1) * a * b))
    law = np.c_[1 - a - b + both, a - both, b - both, both]
    assert law.min() > -1e-8
    return law


def states(z, truth):
    n = len(truth)
    bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
    d, l, a, f = bits.T
    ours = (1 + z["allies"][:, None] - l - f).clip(0)
    foes = (z["enemies"][:, None] - d - a).clip(0)
    implied = np.stack([ours == 0, foes == 0, ours > foes, ours < foes], 2)
    drivers = np.broadcast_to(np.c_[bits, d * l, a * f], (n, 16, 6))
    extra = np.concatenate([drivers, implied], 2).astype(float)
    actual = truth @ np.array([1, 2, 4, 8])
    return extra, actual


def evaluate(z, y, base, v, peers, cv, wide):
    n = len(base)
    result = {}
    events = np.column_stack([y[t] for t in ("double", "lost", "ally", "fall")])
    drivers, actual = states(z, events)
    rows = np.arange(n)
    own = actual % 4
    first = np.eye(4)[own][:, 1:]
    live = z["allies"] > 0
    possible = live & ((z["enemies"] - y["double"]) > 0)
    for tr, te in zip(*cv, strict=True):

        def scale(a, tr=tr):
            train = a[tr]
            return ((a - train.mean(0)) / train.std(0).clip(0.025)).clip(-5, 5)

        x = np.c_[np.ones(n), scale(base)]
        current = np.c_[x, scale(v["current"])]
        turn = np.c_[x, scale(v["turn"])]
        move = np.c_[x, scale(v["move"])]
        plus = np.c_[current, scale(peers["live"])]

        def simple(a, target, tr=tr, te=te):
            return expit(a[te] @ logistic(a[tr], y[target][tr], penalty=100))

        def save(name, values, te=te):
            if name not in result:
                result[name] = np.full((n, values.shape[1]), np.nan)
            result[name][te] = values

        # Exact Ramsdellite comparison with identical pricing and odds ratio.
        start = logistic(np.c_[x[tr], 6 * first[tr]], y["win"][tr], penalty=100)
        price = expit((x[te] @ start[:-3])[:, None] + np.r_[0, 6 * start[-3:]])
        link = logistic(np.c_[x[tr], 6 * y["double"][tr]], y["lost"][tr], penalty=100)
        ratio = np.exp(6 * link[-1])
        stocks = dict(
            current=joint(simple(current, "double"), simple(current, "lost"), ratio),
            role=joint(simple(turn, "double"), simple(move, "lost"), ratio),
        )
        if wide:
            stocks.update(
                swap=joint(simple(move, "double"), simple(turn, "lost"), ratio),
                frozen=joint(simple(x, "double"), simple(x, "lost"), ratio),
            )
        for name, law in stocks.items():
            save("prior_" + name, (law * price).sum(1, keepdims=True))
        save("direct", simple(current, "win")[:, None])
        save("direct_all", simple(plus, "win")[:, None])
        if wide:
            shaped = np.c_[x, plus[:, x.shape[1] :] / 3, 6 * drivers[:, 0, 8:]]
            save("direct_shape", simple(shaped, "win")[:, None])
        # Fit a common victory price for each of sixteen possible worlds.
        fx = drivers[rows[tr], actual[tr]]
        coef = logistic(np.c_[x[tr], 6 * fx], y["win"][tr], penalty=100)
        b = x.shape[1]
        odds = expit((x[te] @ coef[:b])[:, None] + drivers[te] @ (6 * coef[b:]))
        save("oracle", odds[np.arange(te.sum()), actual[te], None])
        if wide:
            basic = logistic(np.c_[x[tr], 6 * fx[:, :6]], y["win"][tr], penalty=100)
            alt = expit((x[te] @ basic[:b])[:, None] + drivers[te, :, :6] @ (6 * basic[b:]))

        # Fit C=other ally gun kill conditional on shooter outcomes;
        # F=other ally gun death conditional on shooter outcomes and C.
        def extension(a, tr=tr, te=te):
            head = tr & possible
            c0 = logistic(np.c_[a[head], 6 * first[head]], y["ally"][head], penalty=100)
            head = tr & live
            c1 = logistic(np.c_[a[head], 6 * first[head], 6 * y["ally"][head]], y["fall"][head], penalty=100)
            c = expit((a[te] @ c0[:-3])[:, None] + np.r_[0, 6 * c0[-3:]])
            c *= live[te, None] & (z["enemies"][te, None] > np.array([0, 1, 0, 1]))
            logit = (a[te] @ c1[:-4])[:, None] + np.r_[0, 6 * c1[-4:-1]]
            f0 = expit(logit) * live[te, None]
            f1 = expit(logit + 6 * c1[-1]) * live[te, None]
            return np.stack([(1 - c) * (1 - f0), c * (1 - f1), (1 - c) * f0, c * f1], axis=1)

        banks = {"live": extension(plus), "blind": extension(current)}
        if wide:
            for tag in ("wrong", "old"):
                banks[tag] = extension(np.c_[current, scale(peers[tag])])
        for tag, world in banks.items():
            for name, law in stocks.items():
                if tag != "live" and name != "current":
                    continue
                blend = world * law[:, None, :]
                mixture = blend.reshape(-1, 16)
                assert np.allclose(mixture.sum(1), 1.0)
                values = np.c_[(mixture * odds).sum(1), blend[:, [1, 3]].sum((1, 2)), blend[:, 2:].sum((1, 2))]
                save(name if tag == "live" else tag, values)
                if wide and tag == "live" and name == "current":
                    save("flat", (mixture * alt).sum(1, keepdims=True))
    assert all(np.isfinite(v).all() for v in result.values())
    print(
        "brier",
        z["delay"],
        {k: round(float(((p[z["now"], 0] - y["win"][z["now"]]) ** 2).mean()), 7) for k, p in result.items()},
        flush=True,
    )
    return result


TASKS = ["win", "ally", "fall"]


def report(z, y, p, split, rows):
    # Episode and first denominators are fixed across models.
    truth = np.column_stack([y[k] for k in TASKS])
    loss = {name: (pred - truth[:, : pred.shape[1]]) ** 2 for name, pred in p.items()}
    ids = z["now"]
    select = {"opportunity": ids, "first": ids[z["first"]], "all": np.arange(len(truth))}
    if split == "strict":
        select.update(
            shared=np.flatnonzero(z["active"] & z["shared"]),
            many=np.flatnonzero(z["active"] & z["many"]),
            elsewhere=np.flatnonzero(z["active"] & ~z["shared"] & z["engaged"]),
            alone=np.flatnonzero(z["active"] & ~z["engaged"]),
        )
        if z["delay"] == 32:
            select.update(
                quiet=ids[z["quiet"][ids]],
                blocked=np.flatnonzero(~z["active"]),
                repeat=np.setdiff1d(ids, ids[z["first"]]),
            )
    for scope, idx in select.items():
        frame = z["frame"].iloc[idx]
        for key, risk in loss.items():
            if key == "current":
                continue
            if scope not in ("opportunity", "first", "all") and key not in (
                "prior_current",
                "direct_all",
                "blind",
                "wrong",
                "role",
            ):
                continue
            if scope == "all" and key.startswith("prior_") and key != "prior_current":
                continue
            width = 3 if key in ("blind", "wrong", "old") else 1
            summarize(
                rows,
                frame,
                f"tick{z['delay']}",
                split,
                scope,
                key + "_vs_current",
                TASKS[:width],
                risk[idx, :width],
                loss["current"][idx, :width],
            )
        if scope in ("opportunity", "first", "all"):
            for key in ("direct", "direct_all", "prior_role", "swap"):
                if key not in p:
                    continue
                summarize(
                    rows,
                    frame,
                    f"tick{z['delay']}",
                    split,
                    scope,
                    key + "_vs_role",
                    ["win"],
                    loss[key][idx, :1],
                    loss["role"][idx, :1],
                )


def episodes(z, y, p, rows):
    # Rank the currently aligned ally-rival pair without looking ahead.
    # A hit need not involve the nominated pair. Count those separately.
    active = z["now"]
    win = p["current"][:, 0]
    for j, (task, metric) in enumerate((("ally", "attack"), ("fall", "risk")), 1):
        score = p["current"][:, j]
        which = z[metric].reshape(len(score), -1)
        directional = which.max(1) > 0
        pair = which.argmax(1)
        actor, foe = pair // 10, pair % 10
        nomination = np.c_[actor, foe] if j == 1 else np.c_[foe, actor]
        exact = (nomination == z[task + "_pair"]).all(1) & directional
        line = z["forms"]["current"]["lines"]
        shared = line[np.arange(len(score)), foe] & directional
        choose = active[score[active] >= 0.35]
        first = choose[np.unique(z["r"][choose], return_index=True)[1]]
        hit = first[y[task][first]]
        miss = first[~y[task][first]]
        lag = z[task + "_lag"]
        rows.append(
            dict(
                panel="alarm",
                scope="first",
                design="current",
                split="strict",
                endpoint=task,
                n=len(first),
                one=score[first].mean(),
                two=y[task][first].mean(),
                hits=len(hit),
                exact=exact[hit].sum(),
                rounds=len(z["first"]),
                lead_s=np.median(lag[hit]) / 64,
                lead32=(lag[hit] >= 32).sum(),
            )
        )
        print(
            "calls",
            task,
            len(first),
            len(hit),
            exact[hit].sum(),
            score[first].mean(),
            np.median(lag[hit]) / 64,
            flush=True,
        )
        for subset in (hit[shared[hit] & exact[hit]], miss[shared[miss]], hit[exact[hit] & (lag[hit] >= 32)]):
            if not len(subset):
                continue
            i = subset[(score[subset] - p["blind"][subset, j]).argmax()]
            frame = z["frame"].iloc[i]
            print(
                "example",
                task,
                frame.series,
                frame.demo,
                frame["round"],
                z["tick"][i],
                z["age"][i],
                "K V nomination ally fall",
                slot(z["killer"][i]),
                slot(z["victim"][i]),
                *[slot(pos) for pos in np.r_[nomination[i], z["ally_pair"][i], z["fall_pair"][i]]],
                "lags double lost ally fall",
                *[z[key + "_lag"][i] for key in ("double", "lost", "ally", "fall")],
                "blind live price_before price_after",
                np.round([p["blind"][i, j], score[i], p["prior_current"][i, 0], win[i]], 4),
                "win",
                y["win"][i],
                flush=True,
            )
    # Among same-clock threats to the shooter and peers, distinguish which
    # fight occurred first, leaving ties and no such event in neither.
    rowsub = np.flatnonzero(z["active"] & z["shared"])
    s = z["forms"]["current"]["lines"][rowsub]
    helper = z["attack"][rowsub].max(1)
    threat = z["risk"][rowsub].max(1)
    helped = (helper * s).max(1) > (threat * s).max(1)
    rival = z["ally_pair"][rowsub, 1]
    contested = s[np.arange(len(rowsub)), rival] & (rival >= 0)
    aid = contested & (z["ally_lag"][rowsub] < z["lost_lag"][rowsub])
    early = z["lost_lag"][rowsub] < z["ally_lag"][rowsub]
    labels = np.c_[aid, early, y["win"][rowsub]]
    for name, keep in (("ally_aligned", helped), ("rival_aligned", ~helped)):
        sample = rowsub[keep]
        summarize(
            rows,
            z["frame"].iloc[sample],
            "timing",
            "pooled",
            "shared",
            name,
            ["ally_before_loss", "loss_before_ally", "win"],
            labels[keep],
            np.zeros_like(labels[keep]),
        )
        print(name, len(sample), labels[keep].mean(0), flush=True)


def main():
    d, init, _, _ = cohort()
    b = history()
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    rows = []
    for delay in (32, 16, 48):
        z, base, v, y = landmark(init, b, e, delay)
        peers = geometry(z, partners(z, e, y))
        for split, cv in groups(d, z):
            if delay != 32 and split != "strict":
                break
            wide = delay == 32 and split == "strict"
            p = evaluate(z, y, base, v, peers, cv, wide)
            report(z, y, p, split, rows)
            if wide:
                assert abs(((p["prior_current"][z["now"], 0] - y["win"][z["now"]]) ** 2).mean() - 0.15283952) < 1e-7
                episodes(z, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "maghemitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
