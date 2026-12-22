"""Wavellite. Friendly overlap, shooting order and survival.

Variscite development cohort. Pause a second after a single opposing
gun kill with unchanged roster, both teams and round still active and
at least two living friendly players. Distinct overlapping perspectives
and times allowed. No future filtering. Clean names the first unique
friendly gun discharger by five seconds with at least one second before
any gun discharge or opposing gun HP on either side. Any earlier action,
ambiguity or no qualifying event counts as none. Survive requires that
shooter to deal opposing gun HP from discharge through one second later
and remain alive over this interval or to earlier round end. Join
requires another ally discharge strictly after the clean shooter and
within one second, with no implied target or intent. Assist counts any
other friendly opposing gun HP during that interval, Shared_hit requires
the other ally damage a first opponent hit by that shooter, in any order.

Primary comparison is the prospective summed Brier of Cover vs Direct
for Survive. Every decision receives a distribution over five friendly
slots and none. Conditioning on observed shooter, clean and join is for
training or explicitly retrospective evaluation only. Fixed event-rate
logistic and within-team softmax models as in Variscite. Direct trains
both stages on each target. Same_role uses the target rate with Clean
assignments. Base, Space, Cover, Prior, Reverse and Wrong use the same
clean shooter distribution (Variscite Combined) times the conditional
conversion probability for every hypothetical actor. Base uses friendly
telemetry, estimates of screen and anonymous report counts. Space adds
geometry, Cover adds ally orientation overlap. Mixture marginalizes
over predicted Join using separate conversion fits with and without it.
Lanes refreshes shooter allocation with both geometry and overlap.
The Clean task compares refreshed allocations only.

Openings use 24 horizontal probes from every living friend on the static
map, at eight relative bearings and 250, 650 and 1200 units, terminating
12 units below eye height. Compute open and mutually accessible lanes,
then ally aim alignment with and without clip, reload and flash gating.
Cross angle weights discount collinear sightlines. Prior freezes ally
heading a half second earlier at current pose. Reverse flips yaw. Wrong
assigns overlap to a cyclic living teammate. These probes do not use
enemy locations or dynamic smoke. Variscite inputs include estimated
screens accounting for smoke, flash, walls and view, eight-tick anonymous
step and gun reports with radius and teammate masking, and zones inferred
from such reports. Assume friendly telemetry can be shared. Actual
perception, communication, intent and causation are unknown.

Secondary ordered pair prediction allocates Join mass across teammates
by conditional softmax. Same-tick tied partners score as no unique pair,
with their small probability included in the Join approximation. Base
uses relative distance and candidate activity and readiness. Space adds
shared lines. Current, Past and Turned add aim alignment. Partner_given
assumes that the first shooter and existence of a unique second are
known, with at least two candidates. Tied top ranks split credit.

Strict excludes teams, event and map. Teams permits maps. Maps holds out
map alone. Gains are Brier reductions with fixed-fit series intervals.
Given evaluates conversion among observed clean shooters. Partner_given
compares accuracies. First uses earliest threshold per round and side,
counts hits, also correct clean shooter names irrespective of conversion.
Lead and any_lead are median seconds to named and first discharge on hits.
First and Outcome gains are observed minus predicted. Outcome compares
realized conversion, joining and wins with frozen Space conversion or
Compact logistic win estimates among clean shooters, retrospectively.
Early_join within 16 ticks, late_join 17 to 64. Aligned is a potential
armed ally alignment score >=.4, uncovered is zero. All secondary tests
exploratory. Anonymous slots one-based in printed examples, 64 Hz ticks,
zero indicates no unique shooter and 999 means no event in window.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from varisciteview16 import dataset, features, logistic, softmax
from zephyrview16 import eye, gaze


def labels(y):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [y["r"], y["r"] + 1])
    n = len(lo)
    follow = np.full(n, 999)
    partner = np.full(n, -1)
    assist, shared = np.zeros((2, n), bool)
    for k in np.flatnonzero(y["clean"]):
        _, tick, i, j, gun, kind, dmg = raw[lo[k] : hi[k]].T
        offset = tick - y["tick"][k] - y["shoot"][k]
        shooter = y["actor"][k]
        others = (i >= 0) & (i != shooter) & (i // 5 == shooter // 5)
        window = (offset > 0) & (offset <= 64) & (gun == 1)
        follow[k] = offset[others & window & (kind == 2)].min(initial=999)
        choices = np.unique(i[others & window & (kind == 2) & (offset == follow[k])])
        if len(choices) == 1:
            partner[k] = choices[0]
        hp = (gun == 1) & (kind == 0) & (dmg > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        ally = others & window & hp
        assist[k] = ally.any()
        own = hp & (i == shooter) & (offset >= 0) & (offset <= 64)
        if own.any():
            first_target = j[own & (offset == offset[own].min())]
            shared[k] = (ally & np.isin(j, first_target)).any()
    y.update(
        partner=partner,
        follow=follow,
        assist=assist,
        shared_hit=shared,
        survive=y["clean"] & y["hit_survived"],
        join=y["clean"] & (follow < 999),
    )
    print("survive, join, assist, shared", y["survive"].sum(), y["join"].sum(), assist.sum(), shared.sum(), flush=True)


def norm(z):
    return np.linalg.norm(z, axis=-1)


def geometry(d, y, bank):
    g, i, size = y["group"], y["slots"], y["size"]
    pos = y["pos"][g]
    arena = d["map"].to_numpy()[y["r"]][g]
    now = bank[pos, 8, i]
    loc = eye(now)
    previous = bank[pos, 4, i]
    gaze_now = gaze(now)
    gaze_old = gaze(previous)
    ready = (now[:, 8] > 0) & (now[:, 9] == 0) & (now[:, 14] <= 0)
    begin = size.cumsum() - size
    pitch = np.deg2rad(now[:, 4])
    direction = np.deg2rad(now[:, 3])
    angles = np.deg2rad(np.array([0, -25, 25, -65, 65, -120, 120, 180]))
    theta = direction[:, None] + angles
    reach = np.array([250, 650, 1200])
    rays = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=2)
    # Use horizontal rays at friendly eye height and one slightly lower
    # target plane. Each candidate sees only map and friendly geometry.
    point = loc[:, None, None, :] + rays[:, :, None, :] * reach[None, None, :, None]
    point[:, :, :, 2] -= 12
    other = np.array([0, 1, 2, 3, 4])
    sender, k = np.where(other[None, :] < size[g, None])
    peer = begin[g[sender]] + k
    valid = sender != peer
    sender = sender[valid]
    peer = peer[valid]
    assert np.all(g[sender] == g[peer])
    opening = np.zeros((len(g), 8, 3), bool)
    allyline = np.zeros((len(sender), 8, 3), bool)
    for name in np.unique(arena):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        idx = np.flatnonzero(arena == name)
        opening[idx] = clear(scene, loc[idx].repeat(24, axis=0), point[idx].reshape(-1, 3)).reshape(-1, 8, 3)
        ids = np.flatnonzero(arena[sender] == name)
        allyline[ids] = clear(scene, loc[peer[ids]].repeat(24, axis=0), point[sender[ids]].reshape(-1, 3)).reshape(
            -1, 8, 3
        )
        del mesh, scene, tri
    mutual = opening[sender] & allyline
    dist = norm(loc[sender] - loc[peer])
    start = np.r_[0, 1 + np.flatnonzero(np.diff(sender))]

    def best(z):
        return np.maximum.reduceat(z, start, axis=0)

    def bands(z):
        return np.c_[z[:, 0].mean(1), z[:, 1:3].mean((1, 2)), z[:, 3:5].mean((1, 2)), z[:, 5:].mean((1, 2))]

    reachability = best(mutual)
    proximity = np.exp(-dist / 550)
    shared = best(mutual * proximity[:, None, None])
    exposure = np.c_[
        bands(opening),
        bands(reachability),
        bands(shared),
        opening.mean(1),
        best(proximity),
        best(proximity * ready[peer]),
        np.abs(pitch),
        ready,
    ]
    ray = point[sender] - loc[peer, None, None]
    length = norm(ray)
    unit = ray / np.maximum(length[:, :, :, None], 1)
    lane = (unit * rays[sender, :, None, :]).sum(3)
    cross = np.sqrt(np.maximum(1 - lane**2, 0))
    pair = dict(
        dist=dist,
        base=np.c_[
            dist / 1800,
            proximity,
            ready[peer],
            now[peer, 5] / 100,
            now[peer, 7] / 5000,
            norm(loc[peer] - eye(previous[peer])) / 120,
            y["signals"][g[peer], i[peer]],
        ],
    )
    pair["space"] = np.c_[pair["base"], bands(mutual)]

    def cover(aim, key):
        toward = (unit * aim[peer, None, None]).sum(3)
        weight = np.exp(7 * (toward - 1) - length / 1700) * mutual
        trained = weight * ready[peer, None, None]
        pair[key] = np.c_[pair["space"], bands(weight), bands(trained * cross)]
        top = best(weight)
        armed = best(trained)
        angle = best(trained * cross)
        return np.c_[bands(top), bands(armed), bands(angle), armed.max((1, 2)), angle.max((1, 2))]

    actual = cover(gaze_now, "current")
    y.update(pair=pair, sender=sender, peer=peer)
    rev = gaze_now.copy()
    rev[:, :2] *= -1
    wrong = begin[g] + (np.arange(len(g)) - begin[g] + 1) % size[g]
    y["line"] = exposure[:, 0]
    y["backing"] = actual[:, -2]
    return dict(
        space=exposure,
        cover=np.c_[exposure, actual],
        prior=np.c_[exposure, cover(gaze_old, "past")],
        reverse=np.c_[exposure, cover(rev, "turned")],
        wrong=np.c_[exposure, actual[wrong]],
    )


def forecast(d, y, rate, actors, geo, bank):
    r, g, slot = y["r"], y["group"], y["slots"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    current = bank[y["pos"][g], 8, slot]
    shooter = slot == y["actor"][g]
    good = y["survive"]
    join = y["join"]
    clean = y["clean"]
    gate = rate["compact"]
    role = actors["angles"]
    states = np.c_[
        gate[g, :6],
        y["enemy_size"][g] / 5,
        current[:, 5:8] / np.array([100, 100, 5000]),
        current[:, 8] > 0,
        current[:, 9:11],
        current[:, 14] > 0,
        actors["compact"],
    ]
    variants = dict(base=states, **{name: np.c_[states, z] for name, z in geo.items()})
    assignment = dict(angles=role, lanes=np.c_[role, geo["cover"]], space=np.c_[role, geo["space"]])
    outcomes = dict(clean=clean, survive=good, join=join)
    for split, lst in folds.items():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(index)))
        names = list(variants) if split == "strict" else ["base", "space", "cover"]
        team = {name: np.zeros(len(r)) for name in ("wait", "given", "survive", "win", "join")}
        shares = {name: np.zeros(len(g)) for name in ("clean", "survive", "join", "lanes", "space")}
        conditional = {(name, what): np.zeros(len(g)) for name in names for what in ["survive", "join"]}
        mixture = np.zeros(len(g))
        for train, test in lst:
            tr, te = train[b], test[b]
            for name in team:
                outcome = clean if name == "given" else y[name]
                use = tr if name != "given" else tr & y["wait"]
                team[name][te] = logistic(gate, use, outcome, te)
            for name in shares:
                z = assignment.get(name, role)
                eligible = outcomes.get(name, clean)
                w = softmax(z, g, shooter, (tr & eligible)[g])
                shares[name][te[g]] = z[te[g]] @ w
            linked = (tr & clean)[g] & shooter
            test_rows = te[g]
            for (name, task), result in conditional.items():
                result[test_rows] = logistic(variants[name], linked, y[task][g], test_rows)
            p = conditional["cover", "join"][test_rows]
            for joined in (True, False):
                use = linked & (join[g] == joined)
                mixture[test_rows] += np.where(joined, p, 1 - p) * logistic(variants["cover"], use, good[g], test_rows)
        for name, values in shares.items():
            exp = np.exp(values.clip(-20, 20))
            shares[name] = exp / np.bincount(g, exp)[g]
        freq = team["wait"] * team["given"]
        pred = dict(clean={}, survive={}, join={})
        for k in ["clean", "space", "lanes"]:
            pred["clean"][k] = freq[g] * shares[k]
        for task in ["survive", "join"]:
            p = pred[task]
            p["direct"] = team[task][g] * shares[task]
            p["same_role"] = team[task][g] * shares["clean"]
            for name in names:
                p[name] = pred["clean"]["clean"] * conditional[name, task]
            p["lanes"] = pred["clean"]["lanes"] * conditional["cover", task]
        pred["survive"]["mixture"] = pred["clean"]["clean"] * mixture
        partners_pred = dual(y, g, b, lst, pred["join"]["cover"]) if split == "strict" else None
        yield split, pred, conditional, team["win"], partners_pred
        print(split, flush=True)


def dual(y, g, b, lst, mass):
    # One model per candidate second role, trained on linked development
    # decisions with a unique partner. No identity is revealed at test.
    i = y["slots"]
    src, dst = y["sender"], y["peer"]
    rows = g[src]
    event = y["partner"] >= 0
    named = i[src] == y["actor"][rows]
    selected = i[dst] == y["partner"][rows]
    fit = named & event[rows]
    assert np.sum(fit & selected) == event.sum()
    scores = {}
    for name, x in y["pair"].items():
        if name == "dist":
            continue
        z = np.zeros(len(src))
        for train, test in lst:
            coeff = softmax(x, src, selected, fit & train[b[rows]])
            te = test[b[rows]]
            z[te] = x[te] @ coeff
        exp = np.exp(z.clip(-20, 20))
        scores[name] = exp / np.bincount(src, exp)[src]
    return scores


def pair_scores(d, y, mass, scores, rows):
    r, g, i = y["r"], y["group"], y["slots"]
    src, dst = y["sender"], y["peer"]
    q = g[src]
    event = y["partner"] >= 0
    named = i[src] == y["actor"][q]
    selected = i[dst] == y["partner"][q]
    target = selected & named
    known = event & (y["size"] >= 3)
    stats = bootstrap(d, r)
    diagnostic = bootstrap(d, r[known])
    losses = {}
    choice = {}
    for name, z in scores.items():
        joint = z * mass[src]
        risk = np.bincount(q, joint)
        np.testing.assert_allclose(risk, np.bincount(g, mass))
        losses[name] = np.bincount(q, (joint - target) ** 2) + (risk - event) ** 2
        best = np.maximum.reduceat(z, np.r_[0, 1 + np.flatnonzero(np.diff(src))])
        ties = z == best[src]
        matches = np.bincount(q, (target & ties) / np.bincount(src, ties)[src])
        choice[name] = matches[known]
        high = np.maximum.reduceat(joint, np.r_[0, 1 + np.flatnonzero(np.diff(q))])
        top = joint == high[q]
        acc = np.bincount(q, (target & top) / np.bincount(q, top)[q])
        ref = "base" if name in ["base", "space"] else "space"
        rows.append(
            dict(
                split="strict",
                test="pair",
                task="order",
                scope="all",
                model=name,
                ref=ref,
                n=len(r),
                count=event.sum(),
                hits=acc.sum(),
                obs=acc.mean(),
                pred=high.mean(),
                loss=losses[name].mean(),
                **stats(losses[ref] - losses[name]),
            )
        )
        rows.append(
            dict(
                split="strict",
                test="partner_given",
                task="order",
                scope="choice",
                model=name,
                ref=ref,
                n=known.sum(),
                hits=choice[name].sum(),
                obs=choice[name].mean(),
                **diagnostic(choice[name] - choice[ref]),
            )
        )
    near = np.maximum.reduceat(-y["pair"]["dist"], np.r_[0, 1 + np.flatnonzero(np.diff(src))])
    nearest = near[src] == -y["pair"]["dist"]
    hits = np.bincount(q, (target & nearest) / np.bincount(src, nearest)[src])[known]
    rows.append(
        dict(
            split="strict",
            test="partner_given",
            task="order",
            scope="choice",
            model="nearest",
            ref="uniform",
            n=known.sum(),
            hits=hits.sum(),
            obs=hits.mean(),
            **diagnostic(hits - 1 / (y["size"][known] - 1)),
        )
    )


def evaluate(d, y, split, pred, conditional, win, partners_pred, rows):
    if split == "strict":
        pair_scores(d, y, pred["join"]["cover"], partners_pred, rows)
    r, g, i = y["r"], y["group"], y["slots"]
    own = i == y["actor"][g]
    actual = own & y["clean"][g]
    ids = np.flatnonzero(actual)
    key = 2 * r + y["side"]
    valid = r >= 0
    groups = dict(all=valid)
    if split == "strict":
        groups.update(
            quiet=y["quiet"],
            silent=y["quiet"] & y["unseen"],
            shared=y["shared"],
            many=y["size"] >= 3,
            sparse=y["size"] == 2,
            attack=y["side"] == 0,
            defend=y["side"] == 1,
        )
    stats = {name: bootstrap(d, r[mask]) for name, mask in groups.items()}
    for task, models in pred.items():
        who = y["actor"]
        event = y[task]
        truth = event[g] & own
        losses = {}
        choices = {}
        for name, z in models.items():
            mass = np.bincount(g, z)
            assert z.min() >= 0 and mass.max() < 1.000001
            losses[name] = np.bincount(g, (z - truth) ** 2) + (event - mass) ** 2
            mat = np.full((len(r), 5), -1.0)
            mat[g, i % 5] = z
            choice = mat.argmax(1) + 5 * y["side"]
            choices[name] = (choice, mat.max(1))
        for scope, mask in groups.items():
            for name, (choice, value) in choices.items():
                if scope != "all" and (task == "clean" or name not in ("cover", "space", "lanes", "mixture")):
                    continue
                ref = dict(
                    base="direct",
                    same_role="direct",
                    direct="direct",
                    space="base",
                    cover="space",
                    lanes="cover",
                    wrong="space",
                    reverse="space",
                    prior="space",
                    mixture="cover",
                ).get(name, "clean")
                if task == "clean":
                    ref = "clean"
                ok = (choice == who) & event
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        scope=scope,
                        test="risk",
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        count=event[mask].sum(),
                        hits=ok[mask].sum(),
                        obs=ok[mask].mean(),
                        pred=value[mask].mean(),
                        loss=losses[name][mask].mean(),
                        **stats[scope]((losses[ref] - losses[name])[mask]),
                    )
                )
            if task == "clean":
                continue
            for ref in ["direct", "base", "same_role", "prior", "reverse", "wrong", "lanes"]:
                if ref not in losses or (scope != "all" and ref not in ("direct", "base")):
                    continue
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        scope=scope,
                        test="paired",
                        model="cover",
                        ref=ref,
                        n=mask.sum(),
                        **stats[scope]((losses[ref] - losses["cover"])[mask]),
                    )
                )
        if task != "clean":
            # Reveal the first actor here only, to isolate conversion from
            # anticipating firing. These metrics are retrospective.
            ci = bootstrap(d, r[g[ids]])
            for (model, name), z in conditional.items():
                if name != task:
                    continue
                choice = z[ids]
                correct = event[g[ids]]
                loss = (choice - correct) ** 2
                ref = "base" if model in ["base", "space"] else "space"
                delta = (conditional[ref, task][ids] - correct) ** 2 - loss
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        scope="all",
                        test="given",
                        model=model,
                        ref=ref,
                        n=len(ids),
                        count=correct.sum(),
                        obs=correct.mean(),
                        pred=choice.mean(),
                        loss=loss.mean(),
                        **ci(delta),
                    )
                )
        for name, (choice, value) in choices.items():
            if name not in ["direct", "cover", "lanes", "mixture", "clean"]:
                continue
            if split != "strict" and name not in ["direct", "cover"]:
                continue
            for cut in dict(clean=[0.20, 0.25], survive=[0.08, 0.12, 0.16], join=[0.04, 0.08])[task]:
                picks = first(key, y["tick"], value, value >= cut)
                if len(picks) < 10:
                    continue
                match = (choice == who) & y["clean"]
                ok = match & event
                hit = picks[ok[picks]]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        scope="all",
                        test="first",
                        model=name,
                        cut=cut,
                        n=len(picks),
                        possible=len(np.unique(key)),
                        available=len(np.unique(key[event])),
                        hits=len(hit),
                        shooter=match[picks].sum(),
                        false=len(picks) - len(hit),
                        early=(~y["wait"][picks]).sum(),
                        obs=ok[picks].mean(),
                        pred=value[picks].mean(),
                        lead=np.median(y["shoot"][hit]) / 64 if len(hit) else None,
                        any_lead=np.median(y["early"][hit]) / 64 if len(hit) else None,
                        responded=y["respond"][hit].sum(),
                        joined=y["join"][hit].sum(),
                        assist=y["assist"][hit].sum(),
                        shared_hit=y["shared_hit"][hit].sum(),
                        won=y["win"][hit].sum(),
                        lethal=(y["killshot"][hit] < 999).sum(),
                        **bootstrap(d, r[picks])(ok[picks] - value[picks]),
                    )
                )
                if split == "strict" and task == "survive" and cut == 0.12 and name == "cover":
                    for subset in [hit[y["join"][hit]], hit, picks[match[picks] & ~ok[picks]], picks[~match[picks]]]:
                        for a in subset[np.argsort(-value[subset])[:2]]:
                            m = d.iloc[r[a]]
                            j = np.flatnonzero((g == a) & (i == choice[a]))[0]
                            print(
                                "example",
                                r[a],
                                m["map"],
                                m["round"],
                                y["tick"][a],
                                choice[a] + 1,
                                value[a],
                                "reports",
                                y["signals"][a, choice[a]],
                                "overlap",
                                y["backing"][j],
                                "who,global,shot,hp,fall,followlag,won",
                                who[a] + 1,
                                y["early"][a],
                                y["shoot"][a],
                                y["hit"][a],
                                y["death"][a],
                                y["follow"][a],
                                y["win"][a],
                            )
    if split != "strict":
        return
    for title, mask in dict(
        all=ids >= 0,
        uncovered=y["backing"][ids] == 0,
        aligned=y["backing"][ids] >= 0.4,
        early_join=y["follow"][g[ids]] <= 16,
        late_join=(y["follow"][g[ids]] > 16) & y["join"][g[ids]],
        alone=~y["join"][g[ids]],
        survived=y["survive"][g[ids]],
        other=~y["survive"][g[ids]],
    ).items():
        pick = ids[mask]
        b = g[pick]
        ci = bootstrap(d, r[b])
        for name, expected in [
            ("survive", conditional["space", "survive"][pick]),
            ("join", conditional["space", "join"][pick]),
            ("win", win[b]),
        ]:
            true = y[name][b]
            rows.append(
                dict(
                    split=split,
                    task=name,
                    test="outcome",
                    scope=title,
                    n=len(b),
                    obs=true.mean(),
                    pred=expected.mean(),
                    count=true.sum(),
                    **ci(true - expected),
                )
            )


if __name__ == "__main__":
    d, t, bank, frames, y = dataset()
    labels(y)
    rate, actors = features(d, t, bank, frames, y)
    geo = geometry(d, y, bank)
    rows = []
    for result in forecast(d, y, rate, actors, geo, bank):
        evaluate(d, y, *result, rows)
    pd.DataFrame(rows).to_csv(OUT / "wavelliteview.csv", index=False, float_format="%.8f")
