"""Scapolite. Spectator geometry at +32 after an injury.
Primary: strict Brier for a player outside the original duel dying to
opposing firearms within two seconds. Both teams, no subsequent
activity required. Keep short rounds. Development clocks only.
Recompute a temporary projection bank for all 3699 +32 Malachite
clocks and verify all arrays on reuse. Fit and score preplant only
(3686 clocks before requiring a candidate). Use Malachite demo folds.
Strict holds out map, teams and event. Teams permits the same map.
Maps only holds out map. Intervals bootstrap whole series of fixed
held errors. Repeated clocks overlap. Secondary probes exploratory.

Here projects static 3D head lines to each rival. Walk averages the
same rays over standing and eight 180-unit offsets snapped to reachable
nav cells. Hold current smoke, flash, stance, scope and aim fixed and
favor continuing the last 32 ticks of movement. Fresh uses last 16.
Lag uses 16 ticks before injury. Reverse negates walk. Flat drops
direction. Peer assigns the next living candidate on the same team.
Wrong rotates the original rival on their team. Open adds only the
chance of possible clear lines, marginal removes original rival terms.
All controls retain current history including sight and motion.
No_gun removes discharge and gun-report inputs, retaining actual damage.
No_step removes the recorded step and possible step-report channels.
Reports are approximate distance masks, not verified hearing.

Death is any enemy firearm loss; same is to the opponent in the initiating
pair. Success means a gun kill and alive to horizon or earlier round end.
Trade adds that the target killed an ally after the pause and before the
return. Hurt means gun HP on the original rival and survival. Net is
success minus death. Contest mass predicts either disjoint outcome;
contest_prob is conditional death among those events only. Split models
multiply mass by conditional direction trained on event rows. Inference
never conditions on actual participation. Product is an interaction
control. Team pricing uses the two side sums of net roles to condition
an injury-side win forecast on training clocks, integrating predictions
linearly at test. Net rows use squared error (summed over both sides
for net_team), all other non-alert rows use Brier.

Quiet actors have neither a clear current line to an opponent nor
personal gunfire or incoming gun HP in the previous half second. Hidden
uses absence of estimated sight instead of the line test. Alerts take
the highest candidate at first threshold crossing per round. Correct_side
counts named contests where the direction also matched. Lead is median
seconds to the outcome among hits. Late requires 64 ticks of lead; clean
also requires 64 ticks before personal gunfire or gun HP in either
direction. Gain is observed minus predicted for alerts, reduction in
error otherwise. Examples use absolute ticks and one-based slots.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayberrycue16 import probes
from camelliaview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.special import softmax
from seleniteview16 import roll
from sight16 import TriangleMesh, rtcore_scene
from startcover16 import clouds
from varisciteview16 import ridge
from zirconoliteview16 import sightlines


def data():
    d = development()[0]
    with np.load(OUT / "malachitebank-local.npz") as z:
        keys = ["r", "tick", "v", "side", "win", "ten_live", "ten_y", "ten_death", "ten_k"]
        t = {k: z[k] for k in keys}
        t.update({k[3:]: z[k] for k in z.files if k.startswith("32_")})
        t["prior"] = z["00_ten_x"][:, 0]
        r = t["r"]
        demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
        _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
        folds = {}
        for split in ("strict", "teams", "maps"):
            tr, te = z["train_" + split], z["test_" + split]
            np.testing.assert_array_equal(tr, tr[:, idx][:, g])
            np.testing.assert_array_equal(te, te[:, idx][:, g])
            assert np.all(te.sum(0) == 1) and not (tr & te).any()
            folds[split] = list(zip(tr[:, idx], te[:, idx], strict=True))
    with np.load(OUT / "tourmalinitebank-local.npz") as q:
        use = q["age"] == 32
        for name in ("r", "tick", "v"):
            np.testing.assert_array_equal(t[name], q[name][use])
        t["access"] = q["access"][use]
    t["tick"] = t["tick"] + 32
    x = t["ten_x"]
    t["live"] = t["ten_live"]
    assert (t["live"] == (x[:, -1, :, 5] > 0)).all()
    t["pre"] = t["public"][:, 2] == 0
    assert np.array_equal(t["pre"], ~(x[:, -1, :, 13] > 0).any(1))
    t["seconds"] = t["public"][:, 1]
    print("clocks", len(r), "rounds", len(np.unique(r)), "alive", t["live"].sum(), flush=True)
    return d, t, g, folds


def angles(d, t):
    x = t["ten_x"][:, -1]
    frame = d.iloc[t["r"]].reset_index(drop=True).assign(seconds=t["seconds"])
    smoke = clouds(frame)
    root = Path.home() / ".awpy"
    n = len(x)
    rays = np.zeros((n, 5, 5, 9, 9, 6), "f")
    weights = {key: np.zeros((n, 10, 9), "f") for key in ("here", "walk", "lag", "reverse", "flat", "fresh")}
    weights["here"][:, :, 0] = 1
    for name, ix in frame.groupby("map").indices.items():
        live = t["live"][ix]
        spot = probes(root / "navs" / f"de_{name}.json", x[ix], live)
        delta = spot - x[ix, :, None, :3]
        mag = np.linalg.norm(delta, axis=3)
        raw = t["ten_x"][ix]
        old = t["prior"][ix]
        current = raw[:, -1, :, :3] - raw[:, 0, :, :3]
        short = raw[:, -1, :, :3] - raw[:, 1, :, :3]
        past = (raw[:, 0, :, :3] - old[:, :, :3]) * (old[:, :, 5, None] > 0)
        still = 1.8 * (np.arange(9) == 0) - mag / 450
        for key, v in dict(walk=current, reverse=-current, flat=current * 0, lag=past * 2, fresh=short * 2).items():
            tilt = (delta * v[:, :, None]).sum(3) / mag.clip(1) / 125
            weights[key][ix] = softmax(still + 1.8 * tilt.clip(-1, 1), axis=2)
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        h, b, j = np.where(live[:, 5:, None] & live[:, None, :5])
        for m in range(0, len(h), 1200):
            part = slice(m, m + 1200)
            r = ix[h[part]]
            i = b[part] + 5
            k = j[part]
            rays[r, i - 5, k] = sightlines(scene, smoke, r, spot[h[part], i], spot[h[part], k], x[r, i], x[r, k])
        del mesh, scene, tri
    forms = {}
    for key, w in weights.items():
        pair = np.einsum("nijkrh,nik,njr->nijh", rays, w[:, 5:], w[:, :5])
        out = np.zeros((n, 10, 10, 3), "f")
        out[:, 5:, :5] = pair[:, :, :, [0, 1, 2]]
        out[:, :5, 5:] = pair[:, :, :, [0, 1, 3]].transpose(0, 2, 1, 3)
        forms[key] = out
    path = Path("/dev/shm/scapoliteview-local.npz")
    bank = dict(r=t["r"], tick=t["tick"] - 32, v=t["v"], live=t["live"], **forms)
    if not path.exists():
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **bank)
        tmp.replace(path)
    else:
        with np.load(path) as old:
            for k, val in bank.items():
                np.testing.assert_array_equal(old[k], val)
    print("verified", path, flush=True)
    return forms


def target(t, a, i, rival):
    y = t["ten_y"][a, i]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    assert (np.diff(raw[:, 0]) >= 0).all()
    time = np.full((*t["live"].shape, 5), 999)
    for b, (r, tick) in enumerate(zip(t["r"], t["tick"], strict=True)):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, ts, left, right, gun, kind, hp = raw[lo:hi].T
        lag = ts - tick
        valid = (lag > 0) & (lag <= 128) & (gun == 1) & (left >= 0)
        pair = valid & (right >= 0) & (left // 5 != right // 5)
        kill = pair & (kind == 1)
        dmg = pair & (kind == 0) & (hp > 0)
        source = np.where(np.arange(10) // 5 == t["side"][b], t["ten_k"][b], t["v"][b])
        for slot, idx, m in (
            (0, right, kill),
            (1, right, kill & (source[right] == left)),
            (2, left, dmg & (source[left] == right)),
            (3, left, valid & (kind == 2)),
            (3, right, dmg),
            (3, left, dmg),
            (4, left, kill),
        ):
            np.minimum.at(time[b, :, slot], idx[m], lag[m])
    death, same, dealt, gun, kill = time[a, i].T
    np.testing.assert_array_equal(y[:, 11], death <= 128)
    np.testing.assert_array_equal(y[:, 7], kill <= 128)
    assert (i // 5 != rival // 5).all()
    safe = t["ten_death"][a, i] > 128
    return dict(
        death=y[:, 11],
        early=death <= 32,
        late=(death >= 64) & (death <= 128),
        clean=(death <= 128) & (gun >= 64) & (death >= 64),
        same=same <= 128,
        different=(death <= 128) & (same == 999),
        success=y[:, 8],
        trade=y[:, 10],
        hurt=(dealt <= 128) & safe,
        kill=y[:, 7],
        fire=y[:, 4],
        net=y[:, 8].astype(float) - y[:, 11],
    ), time[a, i]


def inputs(t, forms):
    live = t["live"]
    eligible = live & (np.arange(10) != t["v"][:, None]) & (np.arange(10) != t["ten_k"][:, None])
    a, i = np.where(eligible)
    k = np.where(i // 5 == t["side"][a], t["ten_k"][a], t["v"][a])
    j = np.where(i // 5 == t["side"][a], t["v"][a], t["ten_k"][a])
    assert (i // 5 == j // 5).all()
    eye = t["ten_x"]
    x = eye[:, -1]
    z = x[:, :, :3]
    who = roll(live)
    ally = (np.arange(10) // 5 == i[:, None] // 5) & live[a] & (np.arange(10) != i[:, None])
    enemy = (np.arange(10) // 5 != i[:, None] // 5) & live[a]
    vec = z[a] - z[a, i, None]
    gap = np.linalg.norm(vec, axis=2)
    reach = np.exp(-gap / 700)
    access = t["access"][:, :, :, 0, 0]
    events = t["ten_events"]
    reports = t["ten_sound"]
    space = t["ten_space"]
    screen = t["ten_view"]

    def motion(slot):
        u = z[a, slot] - eye[a, 0, slot, :3]
        w = z[a, slot] - eye[a, 1, slot, :3]
        speed = np.linalg.norm(u, axis=1)
        yaw = np.deg2rad(x[a, slot, 3] - eye[a, 0, slot, 3])
        return np.c_[
            speed / 125,
            np.linalg.norm(w, axis=1) / 62,
            np.sin(yaw),
            np.cos(yaw),
            access[a, 2, slot],
            (access[a, 2, slot] - access[a, 0, slot]) * 10,
        ]

    def gear(slot):
        val = x[a, slot]
        return np.c_[val[:, 5] / 100, val[:, 6] / 100, val[:, 7] / 5000, val[:, 8] > 0, val[:, 9:11], val[:, 14] > 0]

    counts = live.reshape(len(live), 2, 5).sum(2)
    direct = np.c_[
        np.ones(len(a)),
        i // 5,
        i // 5 == t["side"][a],
        t["seconds"][a] / 90,
        counts[a] / 4,
        gear(i),
        gear(j),
        gear(k),
        motion(i),
        motion(j),
        motion(k),
        reach[np.arange(len(i)), j],
        reach[np.arange(len(i)), k],
        (reach * enemy).max(1),
        (reach * ally).max(1),
        (reach * enemy).sum(1) / 2,
        space[a, i, k],
        space[a, k, i],
        space[a, i].max(1),
        space[a, :, i].max(1),
    ]
    selected = [0, 2, 4, 5, 6, 7, 8, 10, 14]
    line = np.c_[
        screen[a, i, k][:, selected],
        screen[a, k, i][:, selected],
        (screen[a, i] * enemy[:, :, None]).max(1)[:, selected],
        (screen[a, :, i] * enemy[:, :, None]).max(1)[:, selected],
    ]
    recent = np.log1p(events.sum(3))
    cue = np.c_[
        recent[a, i],
        recent[a, k],
        recent[a, j],
        events[a, i, :, :2].sum(2).clip(0, 2),
        reports[a, i].any(3).reshape(len(a), -1),
    ]

    def exposure(key, subject=i, target=k):
        p = forms[key]
        clear = p[a, subject, :, 1]
        out = p[a, subject, :, 2]
        inc = p[a, :, subject, 2]
        # Ally sight to a common rival, held in marginal form.
        team = (np.arange(10) // 5 == subject[:, None] // 5) & live[a] & (np.arange(10) != subject[:, None])
        available = (team[:, :, None] * p[a, :, :, 2]).max(1)
        cover = inc * available
        idx = np.arange(len(a))
        remain = inc.copy()
        remain[idx, target] = 0
        all_fields = np.c_[
            clear.max(1),
            clear.sum(1) / 2,
            out.max(1),
            out.sum(1) / 2,
            inc.max(1),
            inc.sum(1) / 2,
            np.sort(inc, 1)[:, -2],
            np.minimum(out, inc).max(1),
            (inc - out).max(1),
            (out - inc).max(1),
            cover.max(1),
            (inc - cover).max(1),
        ]
        role = np.c_[
            clear[idx, target],
            out[idx, target],
            inc[idx, target],
            cover[idx, target],
            remain.max(1),
            available[idx, target],
        ]
        return 2 * np.c_[all_fields, role]

    static = np.c_[direct, line, cue, exposure("here")]
    peer = roll(eligible)[a, i]
    models = dict(static=static)
    for key in ("walk", "reverse", "lag", "flat", "fresh"):
        models[key] = np.c_[static, exposure(key)]
    models["peer"] = np.c_[static, exposure("walk", peer)]
    models["wrong"] = np.c_[static, exposure("walk", target=who[a, k])]
    models["open"] = np.c_[static, exposure("walk")[:, :2]]
    models["marginal"] = np.c_[static, exposure("walk")[:, :12]]
    # Direct fit with explicit nonlinear exposure by player-state terms.
    e = exposure("walk")
    summary = e[:, [0, 2, 4, 8, 9]]
    state = np.c_[x[a, i, 5] / 100, x[a, i, 8] > 0, x[a, i, 14] > 0, motion(i)[:, 0], reach[np.arange(len(i)), k]]
    models["product"] = np.c_[models["walk"], (summary[:, :, None] * state[:, None, :]).reshape(len(i), -1), summary**2]
    models["no_cue"] = np.c_[direct, line, exposure("here"), exposure("walk")]
    for excluded, drop in (("no_step", 1), ("no_gun", 0)):
        keep = np.arange(6) != drop
        activity = np.c_[
            recent[a, i][:, keep],
            recent[a, k][:, keep],
            recent[a, j][:, keep],
            events[a, i, :, :2].sum(2).clip(0, 2)[:, keep],
            reports[a, i, drop].any(2),
        ]
        models[excluded] = np.c_[direct, line, activity, exposure("here"), exposure("walk")]
    blocked = forms["here"][a, i, :, 1].max(1) == 0
    idle = (events[a, i, 0].sum(1) == 0) & (events[a, i, 3].sum(1) == 0)
    no_screen = (screen[a, i, :, 0] * enemy).max(1) == 0
    groups = dict(
        all=a >= 0,
        quiet=blocked & idle,
        hidden=no_screen & idle,
        same_team=i // 5 == t["side"][a],
        other_team=i // 5 != t["side"][a],
        choice=peer != i,
    )
    assert np.isfinite(models["walk"]).all()
    return models, a, i, k, groups


def estimate(models, g, folds, y, a, pre):
    out = {key: {} for key in folds}
    target = np.column_stack(list(y.values())).astype(float)
    contest = y["success"] | y["death"]
    assert not (y["success"] & y["death"]).any()
    for key, x in models.items():
        # Ridges fit on training demos only. Stage two uses realized
        # participation inside training data. At inference all predictions
        # are unconditional, including absent exchanges.
        direct = ridge(x, target, pre[a], g[a], folds, 40, True)
        cond = ridge(x, y["death"][:, None], pre[a] & contest, g[a], folds, 70, True)
        for split, data in out.items():
            pred = {k: q.clip(0.0001, 0.9999) for k, q in zip(y, direct[split].T, strict=True)}
            pred["net"] = direct[split][:, -1].clip(-1, 1)
            data[key] = pred
            p = direct[split][:, 0] + direct[split][:, list(y).index("success")]
            mass = p.clip(0.001, 0.999)
            prob = cond[split][:, 0].clip(0.001, 0.999)
            data[key + "_split"] = dict(
                death=mass * prob, success=mass * (1 - prob), net=mass * (1 - 2 * prob), mass=mass, prob=prob
            )
    return out


def report(d, t, y, times, out, a, i, k, groups, rows):
    r = t["r"][a]
    tick = t["tick"][a]
    pre = t["pre"][a]
    win = (i // 5 == t["side"][a]) == t["win"][a]
    death, same, dealt, gun, kill = times.T
    risk = {k: v & pre for k, v in groups.items()}
    stats = {k: bootstrap(d, r[m]) for k, m in risk.items()}
    print("pre", pre.sum(), "rounds", len(np.unique(r[pre])), flush=True)
    for split, scores in out.items():
        for key, truth in y.items():
            for group, mask in risk.items():
                if group != "all" and key not in ("death", "success", "same", "net", "trade"):
                    continue
                if split != "strict" and group not in ("all", "quiet"):
                    continue
                for name in (
                    "static",
                    "walk",
                    "walk_split",
                    "flat",
                    "peer",
                    "wrong",
                    "lag",
                    "fresh",
                    "open",
                    "reverse",
                    "marginal",
                    "no_cue",
                ):
                    if key not in scores[name]:
                        continue
                    if split != "strict" and name not in ("walk", "walk_split"):
                        continue
                    if group != "all" and name not in ("static", "walk", "walk_split", "peer"):
                        continue
                    if key not in ("death", "success", "same", "net") and name not in ("static", "walk", "flat"):
                        continue
                    prob = scores[name][key][mask]
                    ref = scores["static"][key][mask]
                    value = truth[mask]
                    loss = (prob - value) ** 2
                    rows.append(
                        dict(
                            split=split,
                            target=key,
                            scope=group,
                            model=name,
                            ref="static",
                            n=mask.sum(),
                            rate=value.mean(),
                            pred=prob.mean(),
                            brier=loss.mean(),
                            **stats[group]((ref - value) ** 2 - loss),
                        )
                    )
            if key in ("death", "success", "same", "net", "trade", "late", "clean"):
                for name, ctrl in (
                    ("walk", "flat"),
                    ("walk", "reverse"),
                    ("walk", "peer"),
                    ("walk", "wrong"),
                    ("walk", "marginal"),
                    ("walk", "lag"),
                    ("walk_split", "walk"),
                ):
                    if key not in scores[name]:
                        continue
                    if split != "strict" and key not in ("death", "success"):
                        continue
                    prob = scores[name][key][pre]
                    ref = scores[ctrl][key][pre]
                    value = truth[pre]
                    loss = (prob - value) ** 2
                    rows.append(
                        dict(
                            split=split,
                            target=key,
                            scope="all",
                            model=name,
                            ref=ctrl,
                            n=pre.sum(),
                            rate=value.mean(),
                            pred=prob.mean(),
                            brier=loss.mean(),
                            **stats["all"]((ref - value) ** 2 - loss),
                        )
                    )
        for group in ("all", "quiet"):
            for key, arrival, cuts in (
                ("death", death, (0.1, 0.2, 0.3)),
                ("success", kill, (0.1, 0.2, 0.3)),
                ("same", same, (0.08, 0.15)),
                ("hurt", dealt, (0.1, 0.2)),
            ):
                if split != "strict" and key not in ("death", "success"):
                    continue
                for name in ("static", "walk", "walk_split"):
                    if key not in scores[name]:
                        continue
                    if split != "strict" and name != "walk":
                        continue
                    prob = scores[name][key]
                    for cut in cuts:
                        ids = first(r, tick, prob, risk[group] & (prob >= cut))
                        if not len(ids):
                            continue
                        hit = y[key][ids]
                        wait = arrival[ids][hit]
                        rows.append(
                            dict(
                                split=split,
                                target=key,
                                scope=group,
                                model=name,
                                ref="call",
                                n=len(ids),
                                rate=hit.mean(),
                                pred=prob[ids].mean(),
                                cut=cut,
                                hits=hit.sum(),
                                late=(wait >= 64).sum(),
                                clean=((wait >= 64) & (gun[ids][hit] >= 64)).sum(),
                                lead=np.median(wait) / 64 if len(wait) else np.nan,
                                win=win[ids][hit].sum(),
                                trade=y["trade"][ids][hit].sum(),
                                same=y["same"][ids][hit].sum(),
                                **bootstrap(d, r[ids])(hit - prob[ids]),
                            )
                        )
                        if (
                            split == "strict"
                            and name == "walk"
                            and group == "quiet"
                            and cut == 0.2
                            and key in ("death", "success")
                        ):
                            for ok in (hit & (arrival[ids] >= 64), hit & (gun[ids] >= 64) & (arrival[ids] >= 64), ~hit):
                                if ok.any():
                                    m = ids[ok]
                                    p = m[np.argmax(prob[m])]
                                    j = a[p]
                                    z = d.iloc[r[p]]
                                    print(
                                        key,
                                        z.event,
                                        z.pair,
                                        z["map"],
                                        z["round"],
                                        tick[p],
                                        "victim",
                                        t["v"][j] + 1,
                                        "attacker",
                                        t["ten_k"][j] + 1,
                                        "actor",
                                        i[p] + 1,
                                        "rival",
                                        k[p] + 1,
                                        round(prob[p], 3),
                                        "time",
                                        times[p],
                                        "won",
                                        win[p],
                                    )
    contest_scores(rows, d, r, out, risk, y, tick, times, win, i)
    pd.DataFrame(rows).to_csv(OUT / "scapoliteview.csv", index=False, float_format="%.8f")


def main():
    d, t, g, folds = data()
    forms = angles(d, t)
    models, a, i, k, groups = inputs(t, forms)
    y, times = target(t, a, i, k)
    out = estimate(models, g, folds, y, a, t["pre"])
    rows = team_result(d, t, g, folds, models, y, a, i, out)
    report(d, t, y, times, out, a, i, k, groups, rows)


def contest_scores(rows, d, r, out, risk, y, tick, times, win, i):
    contest = y["success"] | y["death"]
    all_pre = risk["all"]
    quiet = risk["quiet"]
    for split, models in out.items():
        for name, ref in (
            ("walk", "static"),
            ("walk", "open"),
            ("walk", "flat"),
            ("walk", "peer"),
            ("walk", "wrong"),
            ("walk", "reverse"),
            ("walk", "lag"),
            ("walk", "fresh"),
            ("walk", "no_cue"),
            ("walk", "no_step"),
            ("walk", "no_gun"),
            ("product", "walk"),
        ):
            if split != "strict" and ref not in ("static", "walk", "peer"):
                continue
            for task, target in (("mass", contest), ("prob", y["death"]), ("net", y["net"])):
                for group, risk_mask in (("all", all_pre), ("quiet", quiet)):
                    if group == "quiet" and (
                        split != "strict" or ref not in ("static", "peer", "flat", "open", "no_cue")
                    ):
                        continue
                    mask = (risk_mask & contest) if task == "prob" else risk_mask
                    z = target[mask]
                    p = models[name + "_split"][task][mask]
                    q = models[ref + "_split"][task][mask]
                    loss = (p - z) ** 2
                    rows.append(
                        dict(
                            split=split,
                            target="contest_" + task,
                            model=name + "_split",
                            ref=ref + "_split",
                            scope=group,
                            n=mask.sum(),
                            rate=z.mean(),
                            pred=p.mean(),
                            brier=loss.mean(),
                            **bootstrap(d, r[mask])((q - z) ** 2 - loss),
                        )
                    )
        for task in ("death", "success", "net"):
            for name, ref in (
                ("walk_split", "product"),
                ("walk_split", "static_split"),
                ("product", "walk"),
                ("walk", "no_step"),
                ("walk", "no_gun"),
            ):
                if split != "strict" and ref not in ("product", "static_split"):
                    continue
                z = y[task][all_pre]
                p = models[name][task][all_pre]
                q = models[ref][task][all_pre]
                val = (p - z) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=task,
                        model=name,
                        ref=ref,
                        scope="all",
                        n=len(z),
                        rate=z.mean(),
                        pred=p.mean(),
                        brier=val.mean(),
                        **bootstrap(d, r[all_pre])((q - z) ** 2 - val),
                    )
                )
        for name in ("walk_split", "static_split"):
            prob = models[name]["prob"]
            mass = models[name]["mass"]
            choose = prob >= 0.5
            for cut in (0.2, 0.35, 0.5):
                h = first(r, tick, mass, quiet & (mass >= cut))
                if not len(h):
                    continue
                event = contest[h]
                hit = (y["death"][h] == choose[h]) & event
                if split == "strict" and name == "walk_split" and cut == 0.35:
                    for m in (hit & (times[h, 3] >= 64), event & ~hit, ~event):
                        if m.any():
                            ix = h[m]
                            b = ix[mass[ix].argmax()]
                            v = d.iloc[r[b]]
                            print(
                                "contest",
                                v.pair,
                                v["map"],
                                v["round"],
                                tick[b],
                                i[b] + 1,
                                mass[b],
                                prob[b],
                                times[b],
                                win[b],
                            )
                rows.append(
                    dict(
                        split=split,
                        target="contest_mass",
                        scope="quiet",
                        model=name,
                        ref="call",
                        n=len(h),
                        cut=cut,
                        hits=event.sum(),
                        pred=mass[h].mean(),
                        rate=event.mean(),
                        correct_side=hit.sum(),
                        lead=np.median(np.where(y["death"][h], times[h, 0], times[h, 4])[event]) / 64
                        if event.any()
                        else np.nan,
                        late=(event & (np.where(y["death"][h], times[h, 0], times[h, 4]) >= 64)).sum(),
                        clean=(
                            event & (times[h, 3] >= 64) & (np.where(y["death"][h], times[h, 0], times[h, 4]) >= 64)
                        ).sum(),
                        win=(win[h] & event).sum(),
                        **bootstrap(d, r[h])(event - mass[h]),
                    )
                )


def team_result(d, t, g, folds, models, y, a, i, out):
    """Linear secondary pricing check over candidate contests, once per
    eligible clock. Actual future net enters training rows only.
    """
    r = t["r"]
    same = i // 5 == t["side"][a]
    n = len(r)
    row = np.arange(n)
    live = t["live"]
    x = t["ten_x"][:, -1]
    v = t["v"]
    k = t["ten_k"]
    team = np.arange(10) // 5 == t["side"][:, None]
    info = np.stack(
        [live, x[:, :, 5] / 100, x[:, :, 7] / 5000, t["access"][:, 2, :, 0, 0], t["access"][:, 2, :, 1, 0]], 2
    )
    core = np.c_[
        np.ones(n),
        t["seconds"] / 90,
        t["side"],
        (info * (team & live)[:, :, None]).sum(1),
        (info * (~team & live)[:, :, None]).sum(1),
        info[row, v],
        info[row, k],
    ]
    role = np.where(same, 0, 1)

    def pool(z):
        f = np.zeros((n, 2, z.shape[1]))
        np.add.at(f, (a, role), z)
        return f.reshape(n, -1)

    z = models["walk"][:, 1:]
    base = np.c_[core, pool(z) / 3]
    pre = t["pre"] & (np.bincount(a, minlength=n) > 0)

    def net(q):
        return pool(q[:, None])

    val = net(y["net"])
    target = t["win"].astype(float)
    assert np.array_equal(target, (d.win.to_numpy()[r] == (t["side"] == 0)))
    fits = ridge(base, np.c_[target, val], pre, g, folds, 65, True)
    # Signed effects of one extra survivor or loss per side from
    # an injury-side perspective, assumed additive.
    rows = []
    stats = bootstrap(d, r[pre])
    for split, models in out.items():
        intercept = fits[split][:, 0].clip(0.001, 0.999)
        prior = fits[split][:, 1:]
        cond = {}
        for name in ("walk", "walk_split", "static_split", "peer_split", "product"):
            q = net(models[name]["net"])
            cond[name] = np.c_[base, q * 4]
        predicted = {key: np.zeros(n) for key in cond}
        design = np.c_[base, val * 4]
        reg = np.eye(design.shape[1]) * 65
        reg[0, 0] = 0
        for tr, te in folds[split]:
            train = tr[g] & pre
            test = te[g]
            mat = design[train]
            coef = np.linalg.solve(mat.T @ mat + reg, mat.T @ target[train])
            for name, q in cond.items():
                predicted[name][test] = (q[test] @ coef).clip(0.001, 0.999)
        for name, prob in predicted.items():
            for task in ("victory", "net_team"):
                if task == "victory":
                    base_loss = (target - intercept) ** 2
                    loss = (target - prob) ** 2
                else:
                    base_loss = ((val - prior) ** 2).sum(1)
                    loss = ((val - cond[name][:, -2:] / 4) ** 2).sum(1)
                rows.append(
                    dict(
                        split=split,
                        target=task,
                        model=name,
                        scope="clocks",
                        ref="team_direct",
                        n=pre.sum(),
                        brier=loss[pre].mean(),
                        **stats((base_loss - loss)[pre]),
                    )
                )
    return rows


if __name__ == "__main__":
    main()
