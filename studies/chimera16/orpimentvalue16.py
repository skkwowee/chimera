"""Orpiment. Does carrier commitment help beyond projected team access?

Spectator-only development clocks. Hemimorphite's 7,201 wound updates.
Keep Hemimorphite's 16 casualty probabilities fixed, so every price
comparison uses the same duel and additional-loss odds. Primary is
Full against Hemimorphite Forward for 20-second plant Brier. The
wounded-side round and composition contrasts are exploratory. Test
whether pricing round conversion after each plant branch helps.
Only training labels determine the conditional prices. Held prices integrate
over the complete distribution, including no casualties and no plant.

Stock uses T-oriented absolute numbers, resources, timing and both
sides' access and omits C4. Holder adds the carrier's range and possible
plant window. Full adds current approach, selection, zone, threat,
escort and prior loose-bomb estimates. Distance uses directed routes
to static site footprints with Euclidean fallback. Release distance
to a would-be picker is straight. The release is the dropper position,
which can differ from the landing point. Reassign the carrier geometry within T, or
substitute older, static or projected reverse motion. Other casualties
remove one unit of mass uniformly among remaining non-duelists per
side losing someone. Time uses an approximate 115 seconds after freeze.
Planting within 20 seconds does not imply winning.

Roster, equipment, C4 selection, matched zone and drop reports stop at
the wound. They can be 250 ms stale. Latest positions and gun reports
stop at the update. A drawn C4, proximity, threats through walls and
carrier approach cannot establish intent or perception. Ignore the
future pickup field entirely. Keep every unsupported clock.
With no qualifying injury inventory match, use only the common kit,
mark the missing zone and leave any ground origin unknown.
Active C4 is always the observed weapon class at injury.
Stock omits explicit C4 fields. It can use gun readiness. Fixed and
reverse affect the carrier and escort blocks alone, retaining both
teams' identical projected access. Flip reverses those blocks in
held cases alone. Rotate keeps status while reassigning geometry.
Earlier, reverse and wrong assignment can retain useful information.
Oracle and Counter supply the actual near-plant flag for diagnosis only.
Exploratory Anchor uses the stronger Hemimorphite Forward winner
features for conversion including learned effects of a near plant.
Pressure adds a small signed objective block to Forward directly.
Bridge applies a quarter of Anchor's probability shift to Forward.
Alone retains the holder's own motion and activity without the escort
and threat terms. Outside restricts clocks to matched, held, undrawn
C4 outside a recorded zone. Outside_alert filters out drawn C4 and
carriers in a zone, but admits matched unheld cases. All alert rows
take the earliest qualifying clock per round. Lead is in seconds among
correct calls. Strict omits teams, event and map. Team folds retain
map and the map refits omit the map only. Samples overlap. First uses the earliest
eligible wound per round. Series intervals fix the held forecasts.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from hemimorphiteroute16 import ANGLE, FILE, OUT, prepare, read
from hemimorphitescore16 import BASE, FIRE, load, norm
from hemimorphitevalue16 import branches, forecasts, graph, routes, sites
from rhodonitecue16 import groups, logistic
from scipy.special import expit
from tidetail16 import intervals

SLOT = np.arange(10)


def details(z):
    n = len(z["r"])
    held = z["kit"][:, :, 0] > 0
    draw = z["kit"][:, :, 12] == 3
    assert (held.sum(1) <= 1).all() and not (draw & ~held).any()
    # Join by the observable round and time, not by the later helper outcome.
    with np.load(OUT / "willowfinvalue-impact-local.npz") as f, np.load(OUT / "zinniadrop-local.npz") as g:
        np.testing.assert_array_equal(f["r"], g["r"])
        index = pd.MultiIndex.from_arrays([f["r"], f["tick"]])
        first = ~index.duplicated()
        key = index[first].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"]]))
        ok = key >= 0
        pick = np.flatnonzero(first)[key[ok]]
        inv = f["fields"][pick]
        np.testing.assert_array_equal(held[ok], inv[:, :, 0])
        np.testing.assert_array_equal(draw[ok], inv[:, :, 1])
        zone = np.zeros_like(draw)
        zone[ok] = inv[:, :, 2]
        release = np.zeros((n, 8))
        release[ok] = g["record"][pick]
    found = release[:, 0] > 0
    assert not (found & held.any(1)).any()
    assert (release[found, 1] >= 0).all()
    lag = 64 * release[found, 1]
    assert ((lag >= 0) & (lag <= z["tick"][found] - z["start"][found] + 32 * 64)).all()
    np.testing.assert_array_equal(release[found, 3] > 0, lag > z["tick"][found] - z["start"][found])
    # Map the release origin to the nearer of the same two site footprints.
    xyz = release[:, 4:7]
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    onward = np.zeros((n, 2))
    for m, ix in z["frame"].groupby("map").indices.items():
        ix = ix[found[ix]]
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        for k, ids in enumerate(sites(m, tree.data, meta["de_" + m])):
            onward[ix, k] = routes(tree, adj, ids, xyz[ix])[0][..., 0]
    print("inventory", n, ok.sum(), held.any(1).sum(), draw.sum(), (zone & held).sum(), found.sum(), flush=True)
    return dict(held=held, draw=draw, zone=zone, matched=ok, drop=found, release=release, onward=onward)


def grid(z, dist, rem, m):
    # Rank living teammates by their motion-adjusted proximity to the
    # same site. Use the carrier's nearer footprint to choose that site.
    x = z["cur"]
    live = z["live"]
    n = len(x)
    clock = z["frame"].seconds.to_numpy()
    left = (115 - clock).clip(min=0)
    late = np.exp(-left / 18)
    row = np.arange(n)
    kit = z["kit"]
    gun = (kit[:, :, 12] >= 4) & (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    hp = x[:, :, 5] / 100
    force = 0.5 + 0.23 * hp + 0.12 * (x[:, :, 6] > 0) + 0.15 * gun
    de = dist[:, 1]
    pred = 0.5 * (de + dist[:, 2])
    # Effective surviving counts, including the projected sole
    # remaining player, matter for elimination before planting.
    nt = rem[:, :, :5].sum(2)
    nc = rem[:, :, 5:].sum(2)
    site = np.exp(-pred / 720)
    tm = rem[:, :, :5] @ site[:, :, :5].transpose(0, 2, 1)
    cm = rem[:, :, 5:] @ site[:, :, 5:].transpose(0, 2, 1)
    hot = (tm * cm).sum(2)

    def stack(*a):
        return np.stack(np.broadcast_arrays(*(v[:, None] if v.ndim == 1 else v for v in a)), 2)

    static = [left, late, left < 20, np.exp(-clock / 25)]
    for slots in [slice(None, 5), slice(5, None)]:
        for value in (hp, x[:, :, 7] / 4500, gun, kit[:, :, 1], kit[:, :, 2], kit[:, :, 6:10].sum(2), hp < 0.35):
            static.append((value[:, slots] * live[:, slots]).sum(1))
    for k in (z["j"], z["i"]):
        static.extend([hp[row, k], gun[row, k], x[row, k, 7] / 4500])
    features = [
        nt,
        nc,
        nt * nc,
        np.minimum(nt, nc),
        nt - nc,
        (nt - nc) / (nt + nc).clip(min=1),
        late[:, None] * (nt - nc),
        hot,
        tm.max(2),
        cm.max(2),
        np.abs(tm[:, :, 0] - tm[:, :, 1]),
        np.abs(cm[:, :, 0] - cm[:, :, 1]),
    ]
    for count, slots in [(nt, slice(None, 5)), (nc, slice(5, None))]:
        mass = rem[:, :, slots]
        features.extend(
            [
                count < 0.5,
                count == 1,
                count <= 2,
                (count < 0.5) * late[:, None],
                (mass * force[:, None, slots]).sum(2),
                (mass * gun[:, None, slots]).sum(2),
                (mass * hp[:, None, slots]).sum(2),
            ]
        )
    stock = stack(*features)
    k0 = m["held"].argmax(1)
    active = m["held"].any(1) & live[row, k0]
    peer = rotate(live)
    other = peer[row, k0]
    pts = x[:, :, :3]
    heading = degrees(x)
    tr = np.exp(-z["age16"] / 8)
    duel = (z["j"][:, None] == SLOT) | (z["i"][:, None] == SLOT)

    def role(k, mode):
        path = dict(
            advance=pred, fixed=de, reverse=0.5 * (de + dist[:, 3]), shift=0.5 * (de + dist[:, 4]), lag=dist[:, 0]
        )[mode]
        d = path[row, :, k]
        side = d.argmin(1)
        gap = d.min(1)
        loc = path[row, side]
        v = rem[row, :, k] * active[:, None]
        horizon = expit((left - 3.2 - gap / 220) / 1.5)
        soon = np.exp(-gap / 720)
        basic = stack(
            v,
            v * soon[:, None],
            v * (soon**2)[:, None],
            v * (gap / 1600).clip(0, 2.5)[:, None],
            v * horizon[:, None],
            v * late[:, None],
            v * (soon * late)[:, None],
        )
        rel = np.linalg.norm(pts - pts[row, k, None], axis=2)
        near = np.exp(-rel / 560)
        escort = k[:, None] != SLOT
        ahead = expit((gap[:, None] - loc + 60) / 100)
        access = np.exp(-loc / 700)
        aim = np.exp(-heading[row, :, k] / 10)
        targets = np.exp(-heading[row, k, :] / 10)
        enemy = rem[:, :, 5:]
        ally = rem[:, :, :5] * escort[:, None, :5]
        support = ally * (force[:, :5] * near[:, :5])[:, None]
        clear = enemy * (force[:, 5:] * near[:, 5:])[:, None]
        hold = (support * ahead[:, None, :5]).sum(2)
        block = (clear * ahead[:, None, 5:]).sum(2)
        threats = (enemy * (aim[:, 5:] * (0.5 + 0.5 * gun[:, 5:]) * (0.5 + tr[:, 5:]))[:, None]).max(2)
        other_t = (ally * access[:, None, :5]).sum(2)
        other_ct = (enemy * access[:, None, 5:]).sum(2)
        gap_change = (de[row, side, k] - gap).clip(-150, 150) / 100
        motion = (de - path).clip(-150, 150) / 100
        shift = (support * motion[row, side, :5][:, None]).sum(2)
        group = stack(
            hold,
            block,
            threats,
            other_t,
            other_ct,
            support.max(2),
            clear.max(2),
            shift,
            (clear * targets[:, None, 5:]).max(2),
            gap_change,
            gap_change * soon,
            (1 - support.max(2)) * soon[:, None],
            hold * soon[:, None],
            block * soon[:, None],
            (other_t - other_ct) * soon[:, None],
            duel[row, k],
            tr[row, k],
            hp[row, k],
        )
        return basic, group * v[..., None]

    basic, group = role(k0, "advance")
    draw = m["draw"].any(1)
    zone = (m["zone"] & m["held"]).any(1)
    seen = stack(
        draw, zone, m["matched"], active, m["held"].any(1), draw * zone, (m["zone"][:, :5] & live[:, :5]).any(1)
    )
    seen = np.broadcast_to(seen, (*stock.shape[:2], seen.shape[-1]))
    # Last known release point, when previously unheld.
    found = m["drop"]
    xyz = m["release"][:, 4:7]
    reach = np.linalg.norm(pts - xyz[:, None], axis=2)
    near = np.exp(-reach / 620) * live
    part = rem * near[:, None]
    grab = part[:, :, :5].max(2)
    den = part[:, :, 5:].max(2)
    leg = m["onward"].min(1)
    goal = np.exp(-leg / 720)
    fastest = np.where(live[:, :5], reach[:, :5], np.inf).min(1)
    time = left - (fastest + leg) / 220 - 3.2
    loose = stack(
        grab,
        den,
        grab - den,
        goal,
        grab * goal[:, None],
        den * goal[:, None],
        expit(time / 2),
        np.exp(-m["release"][:, 1] / 10),
        m["release"][:, 2],
        found,
    )
    loose *= found[:, None, None]

    def join(b, g):
        return np.concatenate([stock, b, seen, g, loose], 2)

    data = {
        "stock": stock,
        "holder": np.concatenate([stock, basic], 2),
        "full": join(basic, group),
        "state": np.concatenate([stock, basic, seen], 2),
        "loose": np.concatenate([stock, basic, seen, loose], 2),
        "escort": np.concatenate([stock, basic, seen, group], 2),
    }
    # Keep carrier-only motion, role, recent shots and health. Omit the
    # other players' covering positions, aim and approach.
    data["alone"] = join(basic, group[:, :, [9, 10, 15, 16, 17]])
    data["rotate"] = join(*role(other, "advance"))
    for mode in ["fixed", "reverse", "shift", "lag"]:
        data[mode] = join(*role(k0, mode))
    return np.column_stack(static), data


def linked(z, budget, basic, forward, extra, observed, plant, near, law, cv):
    # Retain Forward's wounded-team orientation, count variables and shrinkage.
    n = len(plant)
    result = {k: np.zeros(n) for k in ("anchor", "pressure", "counter")}
    team = np.where(z["j"] < 5, 1.0, -1.0)
    row = np.arange(n)
    need = extra * team[:, None, None]
    for a, b in zip(*cv, strict=True):
        mean = budget[a].mean(0)
        std = budget[a].std(0).clip(0.025)
        x = np.c_[np.ones(n), ((budget - mean) / std).clip(-5, 5)]
        m = x.shape[1]

        def columns(tab, a=a, b=b):
            raw = tab[row[a], observed[a]]
            mu = raw.mean(0)
            sd = raw.std(0).clip(0.025)
            return ((raw - mu) / sd).clip(-5, 5), ((tab[b] - mu) / sd).clip(-5, 5)

        f, g = columns(forward)
        u, v = columns(need)
        tr = np.c_[x[a], basic[row[a], observed[a]], 0.5 * f]
        te = np.concatenate([basic[b], 0.5 * g], -1)
        beta = logistic(np.c_[tr, 0.20 * u], z["win"][a], penalty=100.0)
        cue = (x[b] @ beta[:m])[:, None] + np.concatenate([te, 0.20 * v], -1) @ beta[m:]
        result["pressure"][b] = (law[b] * expit(cue)).sum(1)
        # Plant benefit can differ with remaining manpower.
        slope = np.stack([2 * np.broadcast_to(team[:, None], (n, 16)), 0.5 * basic[:, :, 0]], 2)
        beta = logistic(np.c_[tr, slope[row[a], observed[a]] * plant[a, None]], z["win"][a], penalty=100.0)
        off = (x[b] @ beta[:m])[:, None] + te @ beta[m:-2]
        yes = expit(off + slope[b] @ beta[-2:])
        no = expit(off)
        result["anchor"][b] = (law[b] * (no + near[b] * (yes - no))).sum(1)
        result["counter"][b] = (law[b] * (no + plant[b, None] * (yes - no))).sum(1)
    return result


def price(z, assets, forms, observed, law, plant, cv, split):
    n = len(assets)
    t_win = z["win"] ^ (z["j"] >= 5)
    select = np.arange(n)
    outcome = dict(plant=plant, win=t_win)
    output = {k: {} for k in outcome}
    near = np.zeros_like(law)

    def save(target, name, h, a):
        output[target].setdefault(name, np.zeros(n))[h] = a

    for key, stage in forms.items():
        if split != "strict" and key not in ("stock", "holder", "full", "fixed", "rotate"):
            continue
        state = stage[select, observed]
        assert np.isfinite(stage).all()
        x = np.c_[assets, state]
        m = assets.shape[1]
        for train, test in zip(*cv, strict=True):
            raw = x[train]
            mean = raw.mean(0)
            sd = raw.std(0).clip(0.025)
            a = np.c_[np.ones(len(raw)), ((raw - mean) / sd).clip(-5, 5)]
            always = np.c_[np.ones(test.sum()), ((assets[test] - mean[:m]) / sd[:m]).clip(-5, 5)]
            change = ((stage[test] - mean[m:]) / sd[m:]).clip(-5, 5)

            def score(beta, f=always, w=change, m=m):
                return (f @ beta[: m + 1])[:, None] + w @ beta[m + 1 :]

            delta = law[test]
            beta = logistic(a, plant[train], penalty=100.0)
            p = expit(score(beta))
            save("plant", key, test, (p * delta).sum(1))
            if key not in ("full", "stock", "holder", "rotate", "fixed", "loose"):
                continue
            b = logistic(a, t_win[train], penalty=100.0)
            save("win", key, test, (expit(score(b)) * delta).sum(1))
            if key != "full":
                continue
            near[test] = p
            if split == "strict":

                def perturb(tab, mean=mean, sd=sd, m=m, always=always, beta=beta, test=test, delta=delta):
                    swapped = ((tab[test] - mean[m:]) / sd[m:]).clip(-5, 5)
                    return (expit((always @ beta[: m + 1])[:, None] + swapped @ beta[m + 1 :]) * delta).sum(1)

                save("plant", "flip", test, perturb(forms["reverse"]))
                save("plant", "misplace", test, perturb(forms["rotate"]))
            # Direct with the same current objective features, no future loss branch.
            trainraw = np.c_[assets[train], stage[train, 0]]
            half = trainraw.mean(0)
            scale = trainraw.std(0).clip(0.025)
            aa = np.c_[np.ones(train.sum()), ((trainraw - half) / scale).clip(-5, 5)]
            bb = np.c_[np.ones(test.sum()), ((np.c_[assets[test], stage[test, 0]] - half) / scale).clip(-5, 5)]
            for lab, v in outcome.items():
                co = logistic(aa, v[train], penalty=100.0)
                save(lab, "direct", test, expit(bb @ co))
            # Integrate over the possible plant states.
            beta = logistic(np.c_[a, 3 * plant[train]], t_win[train], penalty=100.0)
            base = score(beta[:-1])
            yes, no = expit(base + 3 * beta[-1]), expit(base)
            save("win", "stage", test, ((p * yes + (1 - p) * no) * delta).sum(1))
            save("win", "oracle", test, ((plant[test, None] * yes + (~plant[test, None]) * no) * delta).sum(1))
    flip = z["j"] >= 5
    for a in output["win"].values():
        a[flip] = 1 - a[flip]
    return output, near


def report(rows, z, split, task, y, p, m):
    first = np.unique(z["r"], return_index=True)[1]
    groups = {"all": np.arange(len(y)), "first": first}
    if split == "strict":
        groups.update(
            released=np.flatnonzero(m["drop"]),
            held=np.flatnonzero(m["held"].any(1)),
            outside=np.flatnonzero(
                m["held"].any(1) & ~m["draw"].any(1) & ~(m["zone"] & m["held"]).any(1) & m["matched"]
            ),
        )
    compare = [("full", a) for a in p if a != "full"]
    compare.extend([("stock", "forward"), ("holder", "stock")])
    if "loose" in p and "state" in p:
        compare.append(("loose", "state"))
    if "stage" in p:
        compare.extend([("stage", "forward"), ("stage", "full"), ("stage", "direct")])
    if "anchor" in p:
        compare.extend([(k, "forward") for k in ["pressure", "anchor", "bridge", "counter"]])
    if "blend" in p:
        compare.extend([("blend", "forward"), ("blend", "full")])
    for group, ix in groups.items():
        loss = {k: (v[ix] - y[ix]) ** 2 for k, v in p.items()}
        diff = np.column_stack([loss[b] - loss[a] for a, b in compare])
        stats = intervals(z["frame"].iloc[ix], np.ones(len(ix)), diff)
        for j, (a, b) in enumerate(compare):
            rows.append(
                dict(
                    split=split,
                    scope=group,
                    task=task,
                    model=a,
                    ref=b,
                    n=len(ix),
                    score=loss[a].mean(),
                    base=loss[b].mean(),
                    gain=diff[:, j].mean(),
                    forecast=p[a][ix].mean(),
                    observed=y[ix].mean(),
                    **{k: v[j] for k, v in stats.items()},
                )
            )
        if split == "strict" and group in ("all", "first", "released"):
            print(split, task, group, {k: round(v.mean(), 6) for k, v in loss.items()}, flush=True)


def calls(rows, z, plant, p, m, dist):
    dt = z["plant"] - z["tick"] - 16
    for name in ("forward", "stock", "full", "holder"):
        q = p[name]
        for threshold in (0.5, 0.65, 0.8):
            # Suppress alerts with cues that the plant is already imminent.
            quiet = ~m["draw"].any(1) & ~(m["zone"] & m["held"]).any(1) & m["matched"]
            if name == "full" and threshold == 0.65:
                ids = np.flatnonzero((q >= threshold) & quiet)
                take = ids[np.unique(z["r"][ids], return_index=True)[1]]
                hit = take[plant[take]]
                rows.append(
                    dict(
                        split="strict",
                        scope="outside_alert",
                        task="plant",
                        model=name,
                        n=len(take),
                        threshold=threshold,
                        coverage=len(take) / len(np.unique(z["r"])),
                        hits=len(hit),
                        miss=len(take) - len(hit),
                        forecast=q[take].mean(),
                        observed=plant[take].mean(),
                        median=np.median(dt[hit] / 64),
                        five=(dt[hit] >= 320).sum(),
                    )
                )
            ids = np.flatnonzero(q >= threshold)
            take = ids[np.unique(z["r"][ids], return_index=True)[1]]
            hit = take[plant[take]]
            early = dt[hit] >= 320
            rows.append(
                dict(
                    split="strict",
                    scope="alert",
                    task="plant",
                    model=name,
                    n=len(take),
                    threshold=threshold,
                    coverage=len(take) / len(np.unique(z["r"])),
                    hits=len(hit),
                    miss=len(take) - len(hit),
                    forecast=q[take].mean(),
                    observed=plant[take].mean(),
                    median=np.median(dt[hit] / 64),
                    five=early.sum(),
                )
            )
            if name == "full" and threshold == 0.65:
                for flag in [True, False]:
                    sub = take[plant[take] == flag]
                    for j in sub[np.argsort(-(q - p["forward"])[sub])[:3]]:
                        k = m["held"][j].argmax()
                        d = z["frame"].iloc[j]
                        print(
                            "plant",
                            bool(flag),
                            d.demo,
                            d["round"],
                            z["tick"][j] + 16,
                            z["i"][j],
                            z["j"][j],
                            "c4",
                            k if m["held"][j].any() else -1,
                            "draw",
                            m["draw"][j].any(),
                            "zone",
                            m["zone"][j, k],
                            "route",
                            dist[j, :3, :, k].round().tolist(),
                            "lead",
                            dt[j] / 64,
                            round(q[j], 4),
                            round(p["forward"][j], 4),
                            bool(z["win"][j]),
                            flush=True,
                        )


def main():
    z = read()
    h = z["age"] == 16
    d, o, basic, extra, truth, valid, dist = prepare(z, h)
    _, rem, _, _ = branches(o)
    plant = o["plant"] - o["tick"] - 16 <= 1280
    m = details(o)
    assets, forms = grid(o, dist, rem, m)
    rows = []
    for split, cv in groups(d, o):
        a = load(z, ANGLE, split)
        gpu = norm(load(z, FIRE, split)["single"][h, 4:])
        cpu = load(z, BASE, split)["pair"][h]
        pair = (gpu + cpu) * 0.5
        law = (pair[:, :, None] * norm(a["union"][h])).transpose(0, 2, 1).reshape(-1, 16)
        np.testing.assert_allclose(law.sum(1), 1)
        assert not law[~valid].any()
        labels = dict(win=o["win"], plant=plant ^ (o["j"] >= 5))
        baseline = forecasts(o, z["budget"][h], truth, basic, dict(forward=extra["forward"]), law, cv, labels, None)
        if split == "strict":
            with np.load(FILE) as f:
                np.testing.assert_allclose(law, f["law"].transpose(0, 2, 1).reshape(-1, 16))
                np.testing.assert_allclose(f["plant"], baseline["plant"]["forward"])
                np.testing.assert_allclose(f["win"], baseline["win"]["forward"])
        p, near = price(o, assets, forms, truth, law, plant, cv, split)
        signed = np.concatenate([forms["holder"][:, :, -7:], forms["full"][:, :, -10:]], 2)
        p["win"].update(linked(o, z["budget"][h], basic, extra["forward"], signed, truth, plant, near, law, cv))
        p["win"]["bridge"] = 0.75 * baseline["win"]["forward"] + 0.25 * p["win"]["anchor"]
        for task, target in [("plant", plant), ("win", o["win"])]:
            p[task].update(baseline[task])
            if task == "win":
                p[task]["blend"] = (p[task]["full"] + p[task]["forward"]) * 0.5
            report(rows, o, split, task, target, p[task], m)
        if split == "strict":
            calls(rows, o, plant, p["plant"], m, dist)
        print("finished", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "orpimentvalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
