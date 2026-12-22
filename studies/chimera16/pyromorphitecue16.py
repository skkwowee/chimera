"""Pyromorphite. Price survival relative to the two bombsites.

Development only. Mimetite's 1,584 spectator forecasts after a gun miss
1..16 ticks after a kill. Require a living teammate and a projected open
rival line. Target shooter-side round win. Light uses the existing
resources, exchange context and predicted first damage branches. Relay
instead fits round win conditioned on the next second's deaths of the
shooter and priority rival in training. At test average over Mimetite's
four joint forecasts, without observing outcomes. Death by any cause
through 64 ticks or round end. No causal, perception or plant claims.

Compact uses side, differences of surviving counts, HP and equipment
value, elapsed time by side, count and HP margins divided by surviving
count, and smoothed log count ratio. Clock also includes elapsed time
past 75 seconds by side. Cover adds proximity of living T and CT players
to both approximate sites from Gapradar. Use directed mesh length, at
least straight distance to the nearest site node. Fall back to straight
distance if disconnected or mesh error >=180 units. Use exp(-length/700)
and favor the site with larger T sum. For each side include sum and max
at that site, sum and max of each player's best proximity, and the lower
site sum. Include the best T minus CT margin across both sites for sums
and maxima. Orient by shooter side. Pilot repeats the earlier exploratory
fit with repeated side, elapsed and redundant best-proximity averages.
Cover removes these terms. Site summaries use no bomb location or
plant data. Light retains the pose's planted flag in its resources.

Direct predicts win from Cover without survival. Pooled expands its
training to all 6,936 Petedunnite clocks. Full includes Light inputs in
the direct win logit. Full_relay uses both sets and survival. Full_gate
and Gate price the predicted first exchange branches instead of deaths,
with and without the additional Light inputs. Full_clock omits site
context from Full. Full_air replaces its routes by straight distances.
Chain uses Light survival without first damage branches. Base omits Light's exchange context in the survival pricing.
Swap reverses which player's death is forecast. Prior replaces the
survival forecast with the training frequencies. Single-player relays
condition only on that death. Oracle supplies realized deaths for
diagnosis only. Roll recomputes Cover after removing the forecast dead
players, freezing everyone else, and fits on the realized branch in
training. Delta adds those changes to Cover. Both retain death flags.

Air uses straight distances. Opposite reverses the CT site order.
Old uses the preceding pose if available with the same live roster.
Attack and Defense use only that side's summaries on top of Clock.
Nearest pools proximity without site identity. Cluster adds how many
Ts are within 350, 700 and 1400 units of the lead site and their mean
proximity. Progress adds T and CT proximity changes at the current lead site
from the previous pose. Air_attack replaces routes with straight distances
in Attack. All are refits. Also test alternate proximity scales. Site features use only poses
and kills through the miss. Nonlethal HP is as of the pose, up to 8 ticks old.

Strict excludes both teams, tournament and map. Teams allows the map.
Maps excludes map alone. First is earliest forecast per round. Repeat
covers the remainder. Positive Brier gains favor the second. Fixed predictions, 10,000 whole-series
bootstrap draws, no multiplicity adjustment. Development pilots informed
the designs. Calibration and alerts report forecast and observed rates.
Alerts keep first crossing per round, then highest probability. Replay
examples selected after scoring.
"""

import hashlib
import json
from pathlib import Path

import mimetitecue16 as mi
import numpy as np
import pandas as pd
from gapradar16 import sites
from mimetitecue16 import ad, development, e, g, m, p, r
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def geography(base):
    now, old, enemy, start = r.poses(base)
    actor = base["actor"]
    active = now[:, :, 5] > 0
    deaths = r.f.k.events()["dead"]
    stamp = (100 * base["r"][:, None] + np.arange(10)[None, :]) * 10**7 + base["t"][:, None]
    j = np.searchsorted(deaths, stamp, side="right") - 1
    active &= ~((j >= 0) & (stamp - deaths[j.clip(0)] <= base["pose_age"][:, None]))
    np.testing.assert_array_equal(active & (np.arange(10)[None, :] // 5 != actor[:, None] // 5), enemy)
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    pos = np.stack([now[:, :, :3], old[:, :, :3]], 1)
    route = np.zeros((*pos.shape[:3], 2))
    air = np.zeros_like(route)
    trusted = np.zeros_like(route, bool)
    for name, ix in base["frame"].groupby("map").indices.items():
        path = root / "navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        pts = pos[ix]
        gap, node = tree.query(pts)
        for k, anchor in enumerate(sites(name, tree.data, meta["de_" + name])):
            direct = cKDTree(tree.data[anchor]).query(pts)[0]
            length = dijkstra(adj.T, indices=anchor, min_only=True)[node]
            good = (gap < 180) & np.isfinite(length)
            route[ix, :, :, k] = np.where(good, np.maximum(direct, length), direct)
            air[ix, :, :, k] = direct
            trusted[ix, :, :, k] = good
    assert np.isfinite(route).all() and (route >= air).all()
    return dict(
        route=route[:, 0],
        air=air[:, 0],
        old=route[:, 1],
        active=active,
        trusted=trusted[:, 0],
        x=now,
        elapsed=(base["t"] - start) / 64,
        actor=actor,
    )


def features(geo, live, variant="route", radius=700):
    x = geo["x"]
    side = np.where(geo["actor"] < 5, 1.0, -1.0)
    time = geo["elapsed"]
    ally = np.arange(10)[None, :] // 5 == geo["actor"][:, None] // 5
    a = (live & ally).sum(1)
    b = (live & ~ally).sum(1)
    sign = (2 * ally - 1) * live
    hp = (x[:, :, 5] * sign).sum(1) / 100
    funds = (x[:, :, 7] * sign).sum(1) / 4500
    count = (a + b).clip(1)
    body = a - b
    compact = np.c_[side, body, hp, funds, side * time, body / count, hp / count, np.log((a + 0.5) / (b + 0.5))]
    clock = np.c_[compact, np.maximum(time - 75, 0) * side]
    pressure = np.exp(-geo.get(variant, geo["route"]) / radius) * live[:, :, None]
    t = pressure[:, :5]
    c = pressure[:, 5:]
    if variant == "opposite":
        c = c[:, :, ::-1]
    at = (np.arange(len(side)), t.sum(1).argmax(1))

    def summary(z):
        near = z.max(2)
        return np.c_[z.sum(1)[at], z.max(1)[at], near.sum(1), near.max(1), z.sum(1).min(1)] * side[:, None]

    attack = summary(t)
    defense = summary(c)
    margin = np.c_[(t.sum(1) - c.sum(1)).max(1), (t.max(1) - c.max(1)).max(1)] * side[:, None]
    return dict(
        compact=compact,
        clock=clock,
        cover=np.c_[clock, margin, attack, defense],
        attack=np.c_[clock, attack],
        defense=np.c_[clock, defense],
        nearest=np.c_[clock, attack[:, 2:4], defense[:, 2:4]],
        pilot=np.c_[
            compact,
            side,
            time * side,
            clock[:, -1],
            margin,
            attack[:, :4],
            attack[:, 2] / 5,
            attack[:, 4],
            defense[:, :4],
            defense[:, 2] / 5,
            defense[:, 4],
        ],
    )


def designs(base, b):
    geo = geography(base)
    active = geo["active"]
    models = features(geo, active)
    raw = base["forms"]["resources"]
    np.testing.assert_allclose(
        models["compact"][:, :4], np.c_[2 * raw[:, 0] - 1, raw[:, 4:7] - raw[:, 7:10]], atol=1e-6
    )
    i = b["ix"]
    np.testing.assert_array_equal(active[i] & (np.arange(10)[None, :] // 5 == b["actor"][:, None] // 5), b["valid"])
    for k in ("air", "old", "opposite"):
        models[k] = features(geo, active, k)["cover"]
    models["air_attack"] = features(geo, active, "air")["attack"]
    pressure = np.exp(-geo["route"] / 700) * active[:, :, None]
    old = np.exp(-geo["old"] / 700) * active[:, :, None]
    lead = pressure[:, :5].sum(1).argmax(1)
    key = np.arange(len(lead)), lead
    side = models["compact"][:, 0]
    t = pressure[:, :5].transpose(0, 2, 1)[key]
    cutoff = np.array([350, 700, 1400])
    cluster = (t[:, :, None] >= np.exp(-cutoff / 700)).sum(1)
    mean = t.sum(1) / active[:, :5].sum(1).clip(1)
    models["cluster"] = np.c_[models["attack"], side[:, None] * cluster, side * mean]
    delta = (pressure - old).transpose(0, 2, 1)[key]
    progress = []
    for x in (delta[:, :5], delta[:, 5:]):
        progress.extend([x.sum(1), x.min(1), x.max(1)])
    models["progress"] = np.c_[models["cover"], side[:, None] * np.column_stack(progress)]
    for k in (350, 1400):
        models[str(k)] = features(geo, active, radius=k)["cover"]
    sub = {key: v[i] for key, v in geo.items()}
    live = sub["active"]
    assert live[np.arange(len(i)), b["priority"]].all()
    roll = []
    for remove in ((), ("actor",), ("priority",), ("actor", "priority")):
        mask = live.copy()
        for name in remove:
            mask[np.arange(len(i)), b[name]] = False
        roll.append(features(sub, mask)["cover"])
    roll = np.stack(roll, 1)
    np.testing.assert_allclose(roll[:, 0], models["cover"][i])
    return models, sub, roll


def forecast(b, w, arms, extra, terms, tr, te):
    """Mimetite Light, Base and Direct_chain for this training split only."""
    prob = mi.exchange(b, w, *arms["full"], tr, te)
    y = b["outcome"][tr]
    observed = (terms[tr] * b["joint"][tr, :-1, None]).sum(1)
    core, st = m.transform(b["core"], tr)
    hold = st(b["core"][te])
    added, st = m.transform(extra, tr)
    train = np.c_[core, 0.35 * added[:, 1:]]
    test = np.c_[hold, 0.35 * st(extra[te])[:, 1:]]
    state = {}
    for name, xx, uu in (("light", train, test), ("base", core, hold), ("chain", train, test)):
        staged = name != "chain"
        x = np.c_[xx, observed] if staged else xx
        coeff = mi.logits(x, y[:, [0, 2]])
        cond = m.logistic(np.c_[x, 4 * y[:, 0]], y[:, 1], penalty=80)
        allcoef = np.c_[coeff, cond[:-1]]
        score = uu @ allcoef[: uu.shape[1]]
        mass = prob if staged else np.ones((len(score), 1))
        if staged:
            contact = score[:, None, :] + terms[te] @ allcoef[uu.shape[1] :]
            score = np.concatenate([contact, score[:, None, :]], axis=1)
        else:
            score = score[:, None, :]
        s, win, r0 = np.moveaxis(m.expit(score), -1, 0)
        r1 = m.expit(score[:, :, 2] + 4 * cond[-1])
        state[name] = (mi.survival(s, r0, r1) * mass[:, :, None]).sum(1)
        np.testing.assert_allclose(state[name].sum(1), 1)
        if name == "light":
            light = (win * mass).sum(1)
    return state, light, train, test, observed, prob


FLAGS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * 4.0


def prices(x, u, truth, win, mode="both"):
    flags = FLAGS.copy()
    if mode == "shooter":
        flags[:, 1] = 0
    if mode == "rival":
        flags[:, 0] = 0
    c = m.logistic(np.c_[x, flags[truth]], win, penalty=80)
    logits = u @ c[:-2]
    if logits.ndim == 1:
        logits = logits[:, None]
    return m.expit(logits + flags @ c[-2:])


def fit(base, b, arms, w, extra, terms, models, roll, cv):
    y = b["outcome"]
    win = y[:, 2]
    i = b["ix"]
    np.testing.assert_array_equal(win, base["y"][i, 4])
    truth = (y[:, 0] + 2 * y[:, 1]).astype(int)
    np.testing.assert_array_equal(FLAGS[truth] / 4, y[:, :2])
    scores = {}
    forecast_state = np.full((len(y), 4), np.nan)
    conditional = np.full_like(forecast_state, np.nan)
    for train, test in zip(*cv, strict=True):
        tr = train[i]
        te = test[i]
        if not te.any():
            continue
        assert not (tr & te).any()

        def store(name, val, te=te):
            scores.setdefault(name, np.full(len(y), np.nan))[te] = val

        state, light, raw, check, observed, prob = forecast(b, w, arms, extra, terms, tr, te)
        forecast_state[te] = state["light"]
        store("light", light)

        def relay(pr, mass=state["light"]):
            return (pr * mass).sum(1)

        def direct(x, u, labels):
            return m.expit(u @ m.logistic(x, labels, penalty=80))

        for key, v in models.items():
            x, st = m.transform(v[i], tr)
            u = st(v[i[te]])
            pr = prices(x, u, truth[tr], win[tr])
            store(key, relay(pr))
            if key in ("compact", "clock"):
                store(key + "_direct", direct(x, u, win[tr]))
            if key in ("clock", "air"):
                store("full_" + key, direct(np.c_[x, raw[:, 1:]], np.c_[u, check[:, 1:]], win[tr]))
            if key != "cover":
                continue
            conditional[te] = pr
            store("direct", direct(x, u, win[tr]))
            store("chain", relay(pr, state["chain"]))
            store("base", relay(pr, state["base"]))
            store("swap", relay(pr, state["light"][:, [0, 2, 1, 3]]))
            store("prior", relay(pr, np.eye(4)[truth[tr]].mean(0)))
            store("oracle", relay(pr, np.eye(4)[truth[te]]))
            for mode in ("shooter", "rival"):
                store(mode, relay(prices(x, u, truth[tr], win[tr], mode)))
            xx, st = m.transform(v, train)
            store("pooled", direct(xx, st(v[i[te]]), base["y"][train, 4]))
            xx = np.c_[x, raw[:, 1:]]
            uu = np.c_[u, check[:, 1:]]
            store("full", direct(xx, uu, win[tr]))
            store("full_relay", relay(prices(xx, uu, truth[tr], win[tr])))
            for tag, design, hold in (("gate", x, u), ("full_gate", xx, uu)):
                c = m.logistic(np.c_[design, observed], win[tr], penalty=80)
                score = hold @ c[: hold.shape[1]]
                branches = np.c_[score[:, None] + terms[te] @ c[hold.shape[1] :], score]
                store(tag, (m.expit(branches) * prob).sum(1))
            for k in ("roll", "delta"):
                src = roll if k == "roll" else roll - roll[:, :1]
                # Keep only training rows when selecting realized branches.
                a = src[tr, truth[tr]]
                aa, scale = m.transform(a, np.arange(len(a)))
                bb = scale(src[te].reshape(-1, a.shape[1])).reshape(te.sum(), 4, -1)
                if k == "delta":
                    aa = np.c_[x, aa[:, 1:]]
                    bb = np.concatenate([np.broadcast_to(u[:, None, :], (*bb.shape[:2], u.shape[1])), bb[:, :, 1:]], 2)
                store(k, relay(prices(aa, bb, truth[tr], win[tr])))
    for val in scores.values():
        assert np.all((val >= 0) & (val <= 1))
    np.testing.assert_allclose((conditional * forecast_state).sum(1), scores["cover"])
    return scores, forecast_state, conditional


def replay(b, sub, pred, state, conditional, j, tag):
    row = b["frame"].iloc[j]
    pressure = np.exp(-sub["route"][j] / 700) * sub["active"][j, :, None]
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "elapsed",
        round(sub["elapsed"][j], 2),
        "shooter",
        g.slot(b["actor"][j]),
        "rival",
        g.slot(b["priority"][j]),
        "outcome",
        b["outcome"][j],
        "T CT access",
        np.round([pressure[:5].sum(0), pressure[5:].sum(0)], 3),
        "state",
        np.round(state[j], 3),
        "prices",
        np.round(conditional[j], 3),
        "light compact clock direct cover",
        np.round([pred[k][j] for k in ("light", "compact", "clock", "direct", "cover")], 4),
        flush=True,
    )


def report(rows, split, b, sub, pred, state, conditional):
    y = b["outcome"][:, 2]
    ids = np.arange(len(y))
    loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
    scopes = dict(all=ids, first=e.first(b, ids))
    if split == "strict":
        assert abs(loss["light"].mean() - 0.162252) < 1.0e-6
        assert abs(loss["pilot"].mean() - 0.155847) < 1.0e-6
        scopes["repeat"] = np.setdiff1d(ids, scopes["first"])
        t = sub["elapsed"]
        scopes.update(
            t=np.flatnonzero(b["actor"] < 5),
            ct=np.flatnonzero(b["actor"] >= 5),
            early=np.flatnonzero(t <= 75),
            late=np.flatnonzero(t > 75),
        )
        active = sub["active"]
        rows.append(
            dict(
                panel="navigation",
                split=split,
                scope="all",
                design="route",
                endpoint="fallback",
                n=active.sum() * 2,
                count=(active[:, :, None] & ~sub["trusted"]).sum(),
            )
        )
    for scope, idx in scopes.items():
        pairs = [(k, "cover") for k in ("light", "clock", "direct", "chain", "full", "air", "gate")]
        if scope in ("all", "first"):
            pairs = [(k, "cover") for k in pred if k != "cover"] + [
                ("light", "pilot"),
                ("light", "compact"),
                ("compact", "clock"),
                ("compact_direct", "compact"),
                ("clock_direct", "clock"),
                ("clock_direct", "direct"),
                ("full", "full_relay"),
                ("clock", "attack"),
                ("full_gate", "full_relay"),
                ("full_clock", "full"),
                ("full_air", "full"),
                ("air_attack", "attack"),
                ("attack", "cluster"),
                ("cover", "progress"),
            ]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
    print(split, {k: round(float(v.mean()), 6) for k, v in loss.items()}, flush=True)
    if split != "strict":
        return
    for key in ("light", "direct", "clock", "cover", "roll", "delta"):
        prob = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], prob[:, None], y[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001)):
            mask = (prob >= lo) & (prob < hi)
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
                        one=prob[mask].mean(),
                        two=y[mask].mean(),
                    )
                )
        for label, v, target in (("win", prob, y), ("loss", 1 - prob, 1 - y)):
            idx = e.first_crossing(b, v, 0.8)
            if len(idx):
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="round",
                        design=key,
                        endpoint=label,
                        threshold=0.8,
                        n=len(idx),
                        one=v[idx].mean(),
                        two=target[idx].mean(),
                        count=target[idx].sum(),
                        rounds=len(scopes["first"]),
                    )
                )
                if key == "cover":
                    for label2, mask in (("correct", target[idx] == 1), ("wrong", target[idx] == 0)):
                        select = idx[mask]
                        if len(select):
                            z = pred["cover"] - pred["clock"]
                            j = select[np.argmax(z[select] if label == "win" else -z[select])]
                            replay(b, sub, pred, state, conditional, j, label + " " + label2)


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, sub, roll = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        pred = fit(base, b, arms, w, extra["light"], branch["full"], models, roll, cv)
        report(rows, split, b, sub, *pred)
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
