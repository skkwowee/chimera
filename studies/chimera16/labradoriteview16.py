"""Labradorite. Which friend is in position to shoot after an opening hit?

Use the Hematite friendly 5v5 pauses (no team gunshot since round start,
no estimated team sight at three samples through pause). The next
cross-team gun HP in five seconds must be a unique opposing pair, and
gunfire, gun damage and death anywhere must wait at least 64 ticks.
A responder is the first distinct friendly slot firing strictly after
that hit in the next second. Simultaneous first responders have no
unique name. Earlier fire, ties and absent contacts remain in prospective
denominators. Fire need not be aimed at the same rival.

Primary is a conditional drill: for each of five possible friendly
participants in that opening hit, forecast the first responder or none.
Assess only the realized actor branch to isolate assignment, with no
observed impact inputs. Test ray fan against motion in held teams.
Prospective combines all branches using the Hematite contact and actor
probabilities from the same training folds. The firing model also
ranks friends in the rarer actual same-opponent HP returns, diagnosed
retrospectively. These are role comparisons, not same-rival probabilities.
Round wins and survival are descriptive outcomes only.

All predictors use shared friendly telemetry, map geometry and estimated
anonymous sound cues as in Hematite. Neither opponent state nor the
eventual contact point is provided. Approximate a player's area of
interest by snapping a fan of 21 points to map navigation cells and
testing the overlap of friendly static sightlines. Ray projections
ignore smoke, flash, crouch, recoil, pitch and scope. Compare stationary,
0.75s extrapolation, reverse movement and cyclic helper reassignment.
A sound variant adds co-occurring reports and directional overlap with
the hypothetical lanes, compared to misassigned and stale reports.
Replay sound estimates do not show who heard or reacted.

Both splits exclude event and teams, strict also excludes test map.
Gain is reduction of summed Brier with residual class (so binary has factor two) or accuracy
difference for rank. First per side-round alerts count mistakes in time,
participant or help as misses. Their gain is observed minus predicted
probability, timing medians among hits in seconds. Intervals resample
series at fixed predictions. Clock samples overlap. Secondary results
exploratory. Given_any conditions on the contact participant,
given_name further conditions on a response. Branch is calibration
for conditional response given contact by the indicated player, close
if nearest friendly is within 300 units, far 600+, shared if both report
a possible step within half a second, high/low based on response forecast.
There linked counts any same-rival HP answer, fatal is death by one
second after contact. First linked counts the initial responder also
first to damage that rival. Unanswered forecasts actor with no unique
later friendly shooter and need not imply defensive failure. Peer shifts
report recipients, Old compares the preceding half second, Common ignores
bearing and interaction terms, Step and Gun isolate the source, Plain
drops the fan. Step estimates use radius, approximate interpolation and
discard bins containing other in-range friendly steps. Gun reports use
a nominal 2000-unit range.

Matched is a separate retrospective audit of the first qualifying
two-sided exchange per round. It contrasts the actual participant with
smaller nearest-teammate distance to the other side. Difference requires
a gap advantage >=300 map units, then subsets by similar total gear
(within 3000), whether the closer side receives or deals opening damage,
or closer side T/CT. Hits vs Old are closer vs farther counts. Gain is
their rate difference. Fresh requires no prior other teammate shot from
pause through impact. Hit is same-rival return damage and Early_hit is
that return before the original participant dies. No opponent pairing or
observed damage enters model inputs or prospective alarm selection.
Slope is a descriptive T minus CT linear regression on all paired
contacts. Gain is the estimated response to a .5 change in the
difference in exp(-nearest distance/600). Adjust for map, elapsed
time, side-specific differences in total gear, low buy, armed count,
participant gear, HP, armed status and movement. Condition_damage also
adjusts for which side takes the hit (a post-pause variable). Refit
1500 whole-series bootstraps. Printed slots 1-based and times ticks from pause (64 Hz).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from hematiteview16 import cues, features, prepare
from history16 import OUT
from ilmeniteview16 import choose, errors, reference
from pairpaths16 import graph
from quinceview16 import heading
from rotateroute16 import bootstrap
from scipy.special import softmax
from sight16 import TriangleMesh, clear, rtcore_scene

ALLY = np.array([np.delete(np.arange(5), i) for i in range(5)])
ID = np.arange(5)[:, None]


def responder(d, t, y):
    row = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rep = np.full(row.max() + 1, len(d))
    np.minimum.at(rep, row, np.arange(len(d)))
    raw = np.load(OUT / "popfire-local.npz")["events"]
    rid = row[t["r"]]
    t["seq"] = rid * 2 + t["side"]
    actor = (t["team"] == t["actor"][:, None]).argmax(1)
    ix = np.arange(len(actor))
    t["who"] = actor
    names = t["team"][ix[:, None], ALLY[actor]]
    for key, timing in (("fires", "support"), ("returns", "reply")):
        hit = np.zeros_like(names, bool)
        for k in np.flatnonzero(y["contact"] & (t[timing] < 999)):
            start = rep[rid[k]]
            a, b = np.searchsorted(raw[:, 0], [start, start + 1])
            _, tick, src, dst, flag, kind, hp = raw[a:b].T
            active = (tick == t["tick"][k] + t[timing][k]) & (flag == 1)
            if key == "returns":
                rival = t["dealer"][k] if t["actor"][k] == t["victim"][k] else t["victim"][k]
                active &= (kind == 0) & (dst == rival) & (hp > 0)
            else:
                active &= kind == 2
            hit[k] = np.isin(names[k], src[active])
            assert hit[k].any()
        print(key, "tie", (hit.sum(1) > 1).sum(), flush=True)
        hit[hit.sum(1) > 1] = False
        y[key] = hit
    print(
        "followed",
        y["fires"].sum(),
        "same rival",
        y["returns"].sum(),
        "return by first",
        (y["fires"] & y["returns"]).sum(),
        flush=True,
    )


def sight(scene, start, end):
    a, b = np.broadcast_arrays(start, end)
    return clear(scene, a.reshape(-1, 3), b.reshape(-1, 3)).reshape(a.shape[:-1])


def fan(scene, tree, now, step):
    face = heading(now[:, :, 3])
    origin = now[:, :, :3].copy()
    origin[:, :, 2] += 62
    offsets = np.array([-60, -35, -15, 0, 15, 35, 60] * 3)
    lengths = np.repeat([300, 750, 1400], 7)
    raw = origin[:, :, None, :] + np.zeros((1, 1, len(lengths), 3))
    raw[:, :, :, :2] += heading(now[:, :, None, 3] + offsets) * lengths[:, None]
    raw[:, :, :, 2] -= 62
    error, key = tree.query(raw, workers=1)
    cell = tree.data[key].copy()
    cell[:, :, :, 2] += 48
    weight = np.exp(-error / 160)
    delta = np.zeros_like(origin)
    delta[:, :, :2] = step * np.minimum(1, 125 / np.linalg.norm(step, axis=2).clip(1))[:, :, None] * 1.5

    def views(direction):
        eyes = origin
        if direction:
            moved = origin + direction * delta
            eyes = np.where(sight(scene, origin, moved)[:, :, None], moved, origin)
        v = cell[:, :, None] - eyes[:, None, :, None]
        distance = np.linalg.norm(v, axis=4)
        unit = v[:, :, :, :, :2] / distance.clip(1)[:, :, :, :, None]
        point = (unit * face[:, None, :, None]).sum(4)
        rays = sight(scene, eyes[:, None, :, None], cell[:, :, None])
        own = rays[:, ID, ID, :] & (point[:, ID, ID, :] > 0.45)
        partner = rays[:, ID, ALLY, :]
        watcher = point[:, ID, ALLY, :]
        together = own & partner
        both = together & (watcher > 0.65)
        diff = (unit[:, ID, ALLY] * unit[:, ID, ID]).sum(4)
        return own, partner, both, together, watcher, diff

    current = views(0)

    def calc(values):
        own, partner, both, together, watcher, diff = values
        options = [together, both, both * (diff < 0.91), together * watcher, own & ~partner, both & ~current[2]]
        return np.stack([(flag * weight[:, :, None]).mean(3) * 5 for flag in options], axis=3)

    return np.concatenate([calc(current), calc(views(1)), calc(views(-1))], axis=3)


def grid(d, t):
    out = np.zeros((len(t["r"]), 5, 4, 18))
    now = t["pos"][:, :, 16]
    step = now[:, :, :2] - t["pos"][:, :, 12, :2]
    for name, idx in d.iloc[t["r"]].groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k in range(0, len(idx), 192):
            w = idx[k : k + 192]
            out[w] = fan(scene, tree, now[w], step[w])
        del mesh, scene, tri
    print("ray mean", out[:, :, :, 1].mean(), flush=True)
    return out


def design(d, t):
    n = len(t["r"])
    pos = t["pos"]
    now = pos[:, :, 16]
    gap = now[:, ALLY, :3] - now[:, ID, :3]
    dist = np.linalg.norm(gap, axis=3)
    near = np.exp(-dist / 600)
    unit = gap[:, :, :, :2] / dist.clip(1)[:, :, :, None]
    face = heading(now[:, :, 3])
    delta = (now[:, :, :2] - pos[:, :, 12, :2]) / 125

    def dot(x, z):
        return (x * z).sum(3)

    # Motion relative to contact candidate, both roles' activity and gear
    state = t["actor_inputs"]["body"]
    arm = t["armed"]
    common = np.stack(
        [
            np.ones_like(dist),
            near,
            near**2,
            dist / 3000,
            (near * arm[:, ALLY]),
            (near * arm[:, ID]),
            (near * (dist == dist.min(2, keepdims=True))),
            np.abs(gap[:, :, :, 2]) / 300,
        ],
        axis=3,
    )
    stance = state[:, :, [0, 2, 3, 5, 6, 7, 13, 15]]
    basic = np.concatenate([common, stance[:, ALLY], np.repeat(stance[:, ID], 4, axis=2)], axis=3)
    extension = np.stack(
        [
            dot(face[:, ID], face[:, ALLY]),
            dot(face[:, ID], unit),
            dot(face[:, ALLY], -unit),
            dot(delta[:, ID], delta[:, ALLY]),
            dot(delta[:, ID], unit),
            dot(delta[:, ALLY], -unit),
            dot(face[:, ID], delta[:, ALLY]),
            dot(face[:, ALLY], delta[:, ID]),
        ],
        3,
    )
    motion = np.concatenate([basic, extension, extension * near[:, :, :, None]], 3)
    rays = grid(d, t)
    ray = np.concatenate([motion, rays[:, :, :, :12]], 3)
    reverse = np.concatenate([motion, rays[:, :, :, :6], rays[:, :, :, 12:]], 3)

    def reports(start, peer=False):
        # Convert sector to world heading at its original bin.
        sectors = t["quadrant"][:, :, start : start + 4]
        age = np.arange(start, start + 4)
        yaw = pos[:, :, 15 - age, 3]
        direction = heading(yaw[:, :, :, None] + np.arange(8) * 45)
        arrow = (sectors[:, :, :, :, None] * direction).sum(3)
        bits = sectors.any(3)
        shots = t["bits"][:, :, start : start + 4]
        if peer:
            bits, arrow, shots = [np.roll(x, 1, axis=1) for x in (bits, arrow, shots)]
        same = (bits[:, ID] & bits[:, ALLY]).any(3)
        linked = (shots[:, ID] & shots[:, ALLY]).any(3)
        heard = bits.any(2)
        fired = shots.any(2)
        own = arrow.sum(2) / np.linalg.norm(arrow.sum(2), axis=2).clip(1)[:, :, None]
        f = heard[:, ALLY]
        g = fired[:, ALLY]
        a = np.broadcast_to(heard[:, ID], same.shape)
        b = np.broadcast_to(fired[:, ID], same.shape)
        # A nominal point 650u out along the candidate's estimated cue.
        line = 650 * own[:, ID] - gap[:, :, :, :2]
        overlap = dot(face[:, ALLY], line) / np.linalg.norm(line, axis=3).clip(1)
        return np.stack(
            [
                a,
                f,
                b,
                g,
                same,
                linked,
                near * f,
                near * a,
                dot(own[:, ID], own[:, ALLY]),
                overlap * a,
                overlap * a * f,
                dot(face[:, ALLY], own[:, ALLY]),
                dot(delta[:, ALLY], own[:, ALLY]),
            ],
            3,
        )

    s = reports(0)
    variants = dict(
        step=np.concatenate([ray, s[:, :, :, [0, 1, 4, 6, 7, 8, 9, 10, 11, 12]]], 3),
        gun=np.concatenate([ray, s[:, :, :, [2, 3, 5]]], 3),
        common=np.concatenate([ray, s[:, :, :, :6]], 3),
        plain=np.concatenate([motion, s], 3),
        distance=basic,
        motion=motion,
        static=ray[:, :, :, :-6],
        fan=ray,
        reverse=reverse,
        wrong=np.concatenate([motion, np.roll(rays[:, :, :, :12], 1, axis=2)], 3),
        sound=np.concatenate([ray, reports(0)], 3),
        old=np.concatenate([ray, reports(4)], 3),
        peer=np.concatenate([ray, reports(0, True)], 3),
    )
    return {k: np.concatenate([v, np.zeros((n, 5, 1, v.shape[3]))], 2) for k, v in variants.items()}


def predict(d, t, y, team, x):
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, b = np.unique(demo, return_index=True, return_inverse=True)
    plans = {k: list(partners(d, r[idx], 0, "both", k == "strict")) for k in ("teams", "strict")}
    fore = reference(t, y, team, b, plans)
    actual = t["who"]
    target = np.c_[y["fires"], ~y["fires"].any(1)]
    labels = y["contact"]
    n = len(r)
    train_x = {k: v[np.arange(n), actual] for k, v in x.items()}
    for name, folds in plans.items():
        _, mass, actor = fore[name]
        result = {k: np.zeros((n, 5, 4)) for k in x}
        for tr, te in folds:
            fit = tr[b] & labels
            test = te[b]
            assert not (test & fit).any()
            for key in x:
                w = choose(train_x[key][fit], target[fit], l2=10)
                result[key][test] = softmax(x[key][test] @ w, axis=2)[:, :, :4]
        yield name, mass[:, None] * actor, result


def evaluate(d, t, y, split, mass, models, rows):
    n = len(mass)
    k = np.arange(n)
    r = t["r"]
    a = t["who"]
    valid = y["contact"]
    hit = y["fires"]
    active = hit.any(1)
    returned = y["returns"]
    answer = returned.any(1)
    # Four non-self alternatives per branch. Sum over all five
    # opening assignments at prediction time.
    names = t["team"][k[:, None], ALLY[a]]
    actor = t["team"] == t["actor"][:, None]
    truth = (actor[:, :, None] & hit[:, None, :]).reshape(n, 20)
    recipient = (hit[:, :, None] & (names[:, :, None] == t["team"][:, None, :])).any(1)
    possible = {}
    objective = {}
    helper = {}
    for name, p in models.items():
        possible[name] = p[k, a]
        joint = mass[:, :, None] * p
        objective[name] = joint.reshape(n, 20)
        helper[name] = np.einsum("nij,ijk->nk", joint, ALLY[:, :, None] == np.arange(5))
        assert np.allclose(helper[name].sum(1), objective[name].sum(1))
    checks = [
        ("motion", "distance"),
        ("fan", "motion"),
        ("fan", "reverse"),
        ("fan", "static"),
        ("fan", "wrong"),
        ("sound", "fan"),
        ("sound", "old"),
        ("sound", "peer"),
        ("sound", "common"),
        ("sound", "step"),
        ("sound", "gun"),
        ("sound", "plain"),
    ]

    def add(task, mask, values, actual, rank=False):
        ci = bootstrap(d, r[mask])
        for new, ref in checks:
            scores = []
            successes = []
            for name in (new, ref):
                p = values[name]
                ok = actual[k, p.argmax(1)]
                scores.append(1 - ok.astype(float) if rank else errors(p, actual))
                successes.append(ok[mask].sum())
            rows.append(
                dict(
                    task=task,
                    split=split,
                    n=mask.sum(),
                    events=actual[mask].sum(),
                    model=new,
                    ref=ref,
                    hits=successes[0],
                    old=successes[1],
                    loss=scores[0][mask].mean(),
                    **ci((scores[1] - scores[0])[mask]),
                )
            )

    add("conditional", valid, possible, hit)
    add("given_any", valid, {s: v.sum(1, keepdims=True) for s, v in possible.items()}, active[:, None])
    add("given_name", active, {s: v / v.sum(1, keepdims=True) for s, v in possible.items()}, hit)
    add("rank", active, possible, hit, True)
    add("rank_return", answer, possible, returned, True)
    all_rows = np.ones(n, bool)
    add("pair", all_rows, objective, truth)
    add("responder", all_rows, helper, recipient)
    add("any", all_rows, {s: v.sum(1, keepdims=True) for s, v in helper.items()}, active[:, None])
    # Nearest helper is a strong nonparametric baseline under the same
    # actor condition. Give exact ties fractional credit.
    loc = t["now"][:, :, :3]
    distance = np.linalg.norm(loc[k[:, None], ALLY[a]] - loc[k, a, None], axis=2)
    nearest = distance == distance.min(1, keepdims=True)
    for task, mask, z in (("fires", active, hit), ("reply", answer, returned)):
        score = (nearest * z).sum(1) / nearest.sum(1)
        ci = bootstrap(d, r[mask])
        for model in ("distance", "motion", "fan", "sound"):
            won = z[k, possible[model].argmax(1)]
            rows.append(
                dict(
                    task=task,
                    split=split,
                    n=mask.sum(),
                    model=model,
                    ref="nearest",
                    hits=won[mask].sum(),
                    old=score[mask].sum(),
                    **ci((won - score)[mask]),
                )
            )
    # Diagnose support given a player takes first contact. Derive
    # probabilities before looking up actual participants. These are not
    # unconditional pregame predictions of an injury or a trade.
    pulse = t["heard"][:, :, :4].any(2)
    near = distance.min(1)
    shared = pulse[k, a] & pulse[k, names[k, distance.argmin(1)] % 5]
    close = near < 300
    assert np.array_equal(t["team"] % 5, np.broadcast_to(np.arange(5), (n, 5)))
    forecast = possible["sound"].sum(1)
    for tag, mask in {
        "close": close,
        "far": near >= 600,
        "middle": ~close & (near < 600),
        "near_shared": close & shared,
        "near_other": close & ~shared,
        "high": forecast >= 0.50,
        "low": forecast < 0.15,
    }.items():
        ix = np.flatnonzero(mask & valid)
        if len(ix) < 10:
            continue
        rows.append(
            dict(
                task="branch",
                split=split,
                model=tag,
                n=len(ix),
                events=active[ix].sum(),
                estimate=forecast[ix].mean(),
                precision=active[ix].mean(),
                linked=answer[ix].sum(),
                round_won=y["win"][ix].sum(),
                fatal=(t["fall"][ix] < 999).sum(),
                lead=np.median(t["lead"][ix]) / 64,
                **bootstrap(d, r[ix])((active - forecast)[ix]),
            )
        )
    # Prospective drill: pick the largest joint probability of
    # first contact role and no subsequent unique shooter.
    no_reply = mass * (1 - models["sound"].sum(2))
    actor_score = no_reply.max(1)
    pick = no_reply.argmax(1)
    right = actor[k, pick] & valid & ~active
    for cut in (0, 0.04, 0.08, 0.10):
        ix = first(t["seq"], t["tick"], actor_score, actor_score >= cut)
        if len(ix) < 10:
            continue
        good = ix[right[ix]]
        rows.append(
            dict(
                task="unanswered",
                split=split,
                model="sound",
                cut=cut,
                n=len(ix),
                events=(valid[ix] & ~active[ix]).sum(),
                estimate=actor_score[ix].mean(),
                hits=len(good),
                miss=len(ix) - len(good),
                precision=right[ix].mean(),
                lead=np.median(t["lead"][good]) / 64 if len(good) else np.nan,
                fatal=(t["fall"][good] < 999).sum(),
                round_won=y["win"][good].sum(),
                **bootstrap(d, r[ix])((right - actor_score)[ix]),
            )
        )
    if split == "teams":
        print(
            "conditional summary",
            [
                (
                    s,
                    possible[s][valid].sum(1).mean().round(4),
                    hit[k, possible[s].argmax(1)].sum(),
                    returned[k, possible[s].argmax(1)].sum(),
                )
                for s in models
            ],
            flush=True,
        )
    for task, values, actual, cuts in [
        ("first_pair", objective, truth, (0, 0.01, 0.02, 0.04)),
        ("first_helper", helper, recipient, (0, 0.02, 0.04, 0.06)),
        ("first_any", {s: v.sum(1, keepdims=True) for s, v in helper.items()}, active[:, None], (0, 0.05, 0.08, 0.10)),
    ]:
        for model in ("motion", "fan", "sound"):
            q = values[model]
            score = q.max(1)
            ok = actual[k, q.argmax(1)]
            for cut in cuts:
                ix = first(t["seq"], t["tick"], score, score >= cut)
                if len(ix) < 10:
                    continue
                good = ix[ok[ix]]

                def med(key, good=good):
                    return np.median(t[key][good]) / 64 if len(good) else np.nan

                rows.append(
                    dict(
                        task=task,
                        split=split,
                        n=len(ix),
                        events=active[ix].sum(),
                        model=model,
                        hits=len(good),
                        miss=len(ix) - len(good),
                        estimate=score[ix].mean(),
                        cut=cut,
                        precision=ok[ix].mean(),
                        lead=med("lead"),
                        hp=med("lag"),
                        shot=med("support"),
                        linked=(hit[good] & returned[good]).sum(),
                        round_won=y["win"][good].sum(),
                        **bootstrap(d, r[ix])((ok - score)[ix]),
                    )
                )
    if split == "teams":
        p = objective["fan"]
        score = p.max(1)
        picks = p.argmax(1)
        correct = truth[k, picks]
        # Use first >=1% if present, otherwise first pause for examples.
        for desc, mask in dict(
            same=correct & (hit & returned).any(1), right=correct, miss=active & ~correct, early=y["early"]
        ).items():
            for threshold in (0.01, 0):
                seq = first(t["seq"], t["tick"], score, score >= threshold)
                select = seq[mask[seq]]
                if len(select):
                    break
            if not len(select):
                continue
            i = select[score[select].argmax()]
            actor, friend = divmod(picks[i], 4)
            meta = d.iloc[r[i]]
            print(
                desc,
                meta["map"],
                meta["round"],
                t["tick"][i],
                threshold,
                "slot",
                t["team"][i, actor] + 1,
                "support",
                t["team"][i, ALLY[actor, friend]] + 1,
                round(score[i], 4),
                "actual",
                (t["actor"][i] + 1 if valid[i] else 0),
                names[i, hit[i]] + 1,
                "lead/hp/shoot/reply/fall",
                *(t[j][i] for j in ("lead", "lag", "support", "reply", "fall")),
                flush=True,
            )


def contrast(d, t, y, rows):
    # This is purely retrospective. It uses the real pairing and is
    # separate from the personal models and all prospective alert masks.
    r = t["r"]
    first_side = np.full((len(d), 2), -1)
    valid = y["contact"]
    first_side[r[valid], t["side"][valid]] = np.flatnonzero(valid)
    host, other = first_side[(first_side >= 0).all(1)].T
    assert (r[host] == r[other]).all() and (t["tick"][host] == t["tick"][other]).all()
    assert (y["win"][host] != y["win"][other]).all()
    k = np.arange(len(r))
    loc = t["now"][:, :, :3]
    a = t["who"]
    gap = np.linalg.norm(loc[k[:, None], ALLY[a]] - loc[k, a, None], axis=2).min(1)
    ii = first(t["seq"][host], t["tick"][host], gap[host], np.ones(len(host), bool))
    host = host[ii]
    other = other[ii]
    close = np.where(gap[host] <= gap[other], host, other)
    far = np.where(gap[host] <= gap[other], other, host)
    delta = gap[far] - gap[close]
    buy = t["state"][:, :, 7].sum(1)
    samebuy = np.abs(buy[close] - buy[far]) < 3000
    incoming = t["victim"] == t["actor"]
    first_shooter = y["fires"].any(1)
    on_target = y["returns"].any(1)
    fresh = first_shooter & (t["other"] > t["lag"])
    for tag, mask in {
        "nearer": delta > 0,
        "difference": delta >= 300,
        "similar_gear": (delta >= 300) & samebuy,
        "receives": (delta >= 300) & incoming[close],
        "deals": (delta >= 300) & ~incoming[close],
        "close_T": (delta >= 300) & (t["side"][close] == 0),
        "close_CT": (delta >= 300) & (t["side"][close] == 1),
    }.items():
        if mask.sum() < 10:
            continue
        i = close[mask]
        j = far[mask]
        ci = bootstrap(d, r[i])
        for name, outcome in {
            "shoot": first_shooter,
            "fresh": fresh,
            "hit": on_target,
            "early_hit": y["live_answer"],
            "receive": incoming,
            "fatal": t["fall"] < 999,
            "win": y["win"],
        }.items():
            rows.append(
                dict(
                    task="matched_" + name,
                    model=tag,
                    n=len(i),
                    hits=outcome[i].sum(),
                    old=outcome[j].sum(),
                    lead=np.median(t["lead"][i]) / 64,
                    **ci(outcome[i].astype(float) - outcome[j]),
                )
            )
    # T minus CT within one duel. The exposure of interest is a
    # half-unit change in exp(-distance/600), e.g. 300 to ~1344 units.
    # No causal interpretation: spacing may reflect roles and intent.
    pos = t["pos"]
    vel = np.linalg.norm(pos[k, a, 16, :2] - pos[k, a, 12, :2], axis=1) / 125
    state = t["state"]
    cov = np.c_[
        buy / 10000, buy < 8500, t["armed"].sum(1), state[k, a, 7] / 5000, state[k, a, 5] / 100, t["armed"][k, a], vel
    ]
    arena = pd.get_dummies(d["map"].iloc[r[host]], dtype=float).to_numpy()
    control = np.column_stack([arena, d.seconds.to_numpy()[r[host]] / 100, cov[host] - cov[other]])
    strength = np.exp(-gap / 600)
    spacing = (strength[host] - strength[other]) * 2
    measures = {
        "shoot": first_shooter,
        "fresh": fresh,
        "hit": on_target,
        "early_hit": y["live_answer"],
        "receive": incoming,
        "fatal": t["fall"] < 999,
        "win": y["win"],
    }
    outcome = np.column_stack([u[host].astype(float) - u[other] for u in measures.values()])
    groups = pd.factorize(d.series.iloc[r[host]])[0]
    m = groups.max() + 1
    wt = np.random.default_rng(162).multinomial(m, np.ones(m) / m, size=1500)[:, groups]
    for tag, x in [("controlled", control), ("condition_damage", np.c_[control, incoming[host]])]:
        design = np.c_[spacing, x]

        def estimate(w, design=design):
            wdesign = design.T * w
            return (np.linalg.pinv(wdesign @ design) @ (wdesign @ outcome))[0]

        slope = estimate(np.ones(len(host)))
        lo, hi = np.quantile(np.stack([estimate(w) for w in wt]), [0.025, 0.975], axis=0)
        for j, key in enumerate(measures):
            if tag == "condition_damage" and key == "receive":
                continue
            rows.append(
                dict(task="slope_" + key, model=tag, n=len(host), series=m, gain=slope[j], low=lo[j], high=hi[j])
            )
    print("matched", len(host), "gap >=300", (delta >= 300).sum(), flush=True)


def main():
    d, t, y = prepare()
    cues(d, t)
    team = features(d, t)
    responder(d, t, y)
    x = design(d, t)
    rows = []
    contrast(d, t, y, rows)
    for split, mass, models in predict(d, t, y, team, x):
        evaluate(d, t, y, split, mass, models, rows)
    pd.DataFrame(rows).to_csv(OUT / "labradoriteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
