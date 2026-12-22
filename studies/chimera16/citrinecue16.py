"""Citrine. Which friend can answer a hit on a teammate?

Development only. Beryl no-screen pauses 32 ticks after a firearm death.
Two or more friends alive with unchanged roster and no estimated enemy
currently on their screens. Keep all pauses including short round ends.
Find the first unique opposing firearm damage source and friendly victim
within the next 96 ticks. Then measure which *different* friend first
deals firearm HP to that same opponent strictly afterward, within 128
ticks of the injury. Simultaneous ties and no response are null. Never
use the source in prediction. A response need not be a deliberate assist.

Primary set before scoring. Conditional on the first friendly injury,
use the identity of that teammate plus only the earlier friendly inputs
to name the helper or none (strict six-state summed Brier). Compare
Body to Cover. Body includes Beryl friendly motion, resources, sampled
prior screens, static and projected terrain fan, alert timing, spacing,
movement and mutual angles. Cover adds the potential helper's open
lines to the same hypothetical locations in front of the teammate.
These static map tests use no opposing poses or future observations.
Project both friendly origins using the last quarter second of movement
with wall checks. Targets at 250,600,1200 units remain fixed. Ignore
smoke for the terrain probes. Keep every candidate alive at the original
pause, without filtering by any subsequent death. No features observed
at the wound other than who was hit. Directional reports and all other
comparisons exploratory.

Anonymous reports in four eight-tick bins are Beryl distance proxies for
steps (1100) and gunfire (2000). Self excluded, local teammate emissions
mask the same channel in that bin. Candidate quadrants are relative to
yaw at the pause. Team sharing is assumed. Pairing tests reports aligned
to the same terrain probe in both views in one time bin. It does not
require or reveal emitter identity. No evidence of hearing or intent.

Motion removes report flags, Single adds angular report features to
Cover. Paired adds co-occurrence in matching sectors. Wrong moves both
sets of listeners' reports to peers. Old duplicates the two older bins.
Delay offsets the helper's bins by 16 ticks in the pairing term only.
Other_sector rotates only the helper's pairing quadrants 90 degrees.
Static retains only the four unprojected common-line summaries.
Open removes wall tests, using analogous angular coverage and spacing.
Wrong_cover rotates shared cover properties across available helpers
for the same victim. Uniform or Close replace the Paired helper shares
with uniform or proximity weighting. 'After' credit uses only the actual
injured player in addition to the earlier team information.

Also forecast in advance, multiplying each possible first victim's
mass by their conditional helper forecast, summing over victims. The
first victim forecast is fixed using Full for every helper model. Direct
instead predicts helper and rate directly from Full. Each conditional
role uses one shared helper allocation fitted to training responders.
Pair keeps all 25 ordered combinations plus null.
A strict same-tick tie
between sources or helpers earns no reply credit. Alive requires the
helper surviving through the same two-second window (or round end).
Trade requires source killing victim and helper then killing source,
both by the same deadline. Late requires the helper's first personal
gunshot from the injury through the hit to be >=32 ticks after injury
and no discharge in the 32 ticks just preceding injury. Shot criterion
includes injury tick, even though reply HP requires strictly later.

Ridge fits aggregate exact sufficient statistics over outer training
demos only. Event rates clipped to [0,1]. Choice adds centered linear
residuals to uniform, floor .005 before normalization. All conditional
targets and choices use training positives only. Strict excludes both
teams, event and map, other refits overlap. Gains favor the named model.
Intervals resample whole development series at fixed forecasts. Calls
select one per round and side above threshold. Leads in seconds from
decision to injury, first personal gunshot after injury and reply HP.
Console examples use 1-based anonymous slots and offsets from pause.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from citrinebank16 import load
from history16 import OUT, development
from peonycue16 import slot
from sight16 import TriangleMesh, clear, rtcore_scene
from teakcue16 import stats
from varisciteview16 import ridge


def outcomes(z):
    n = len(z["r"])
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    hit, reply, shot, v_dead, h_dead, s_dead = np.full((6, n), 999)
    victim, helper, source = np.full((3, n), -1)
    traded, prior, active = np.zeros((3, n), bool)
    for k in range(n):
        _, t, i, j, gun, kind, damage = raw[lo[k] : hi[k]].T
        dt = t - z["tick"][k]
        hp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 0) & (gun == 1) & (damage > 0)
        incoming = hp & (j // 5 == z["side"][k]) & (dt > 0) & (dt <= 96)
        if not incoming.any():
            continue
        lag = dt[incoming].min()
        pair = np.unique(10 * i[incoming & (dt == lag)] + j[incoming & (dt == lag)])
        if len(pair) != 1:
            continue
        a, v = divmod(pair[0], 10)
        hit[k], source[k], victim[k] = lag, a, v
        response = hp & (dt > lag) & (dt <= lag + 128) & (j == a) & (i != v)
        if not response.any():
            continue
        back = dt[response].min()
        other = np.unique(i[response & (dt == back)])
        if len(other) != 1:
            continue
        h = other[0]
        helper[k], reply[k] = h, back
        gunfire = (kind == 2) & (gun == 1) & (i == h)
        prior[k] = (gunfire & (dt < lag) & (dt >= lag - 32)).any()
        shot[k] = dt[gunfire & (dt >= lag) & (dt <= back)].min(initial=999)
        active[k] = (hp & (i == h) & (j == a) & (dt > 0) & (dt <= lag)).any()
        for person, store in ((v, v_dead), (h, h_dead), (a, s_dead)):
            store[k] = dt[(kind == 1) & (j == person) & (dt >= lag) & (dt <= lag + 128)].min(initial=999)
        traded[k] = (
            ((kind == 1) & (j == v) & (i == a) & (dt == v_dead[k])).any()
            and ((kind == 1) & (j == a) & (i == h) & (dt == s_dead[k])).any()
            and v_dead[k] < s_dead[k]
        )
    alive = (helper >= 0) & (h_dead == 999)
    late = (helper >= 0) & ~prior & (shot < 999) & (shot >= hit + 32)
    z.update(
        source=source,
        victim=victim,
        helper=helper,
        injury=hit,
        reply=reply,
        shot_at=shot,
        v_dead=v_dead,
        h_dead=h_dead,
        s_dead=s_dead,
        prior=prior,
        active=active,
        traded=traded,
        alive=alive,
        late=late,
    )
    print(
        "injuries",
        sum(victim >= 0),
        "replies",
        sum(helper >= 0),
        "alive",
        sum(alive),
        "trade",
        sum(traded),
        "late",
        sum(late),
        flush=True,
    )


def initialize():
    z = load()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True).copy()
    meta = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    _, index, group = np.unique(meta, return_index=True, return_inverse=True)
    folds = {}
    for key in ("strict", "maps", "teams"):
        a, b = z["train_" + key], z["test_" + key]
        assert (a[:, index][:, group] == a).all() and (b[:, index][:, group] == b).all()
        folds[key] = list(zip(a[:, index], b[:, index], strict=True))
    g = z["g"]
    m = z["size"][g] - 1
    starts = z["size"].cumsum() - z["size"]
    assert (m >= 1).all()
    v = np.repeat(np.arange(len(g)), m)
    start = m.cumsum() - m
    local = np.arange(len(v)) - start[v]
    h = starts[g[v]] + local
    h += h >= v
    assert (g[h] == g[v]).all() and (v != h).all()
    wrong = start[v] + (local + 1) % m[v]
    z.update(frame=frame, group=group, folds=folds, v=v, h=h, wrong=wrong, count=m, start=start, team_start=starts)
    outcomes(z)
    return z


def pairspace(z):
    v, h = z["v"], z["h"]
    x = z["past"][:, 4]
    old = z["past"][:, 2]
    pos = x[:, :3].copy()
    pos[:, 2] += 64 - 18 * x[:, 11]
    drift = x[:, :3] - old[:, :3]
    drift[:, 2] = 0
    angle = np.deg2rad(x[:, 3])
    aim = np.c_[np.cos(angle), np.sin(angle)]
    dv = pos[v] - pos[h]
    gap = np.linalg.norm(dv, axis=1)
    unit = dv[:, :2] / np.maximum(1, gap[:, None])
    facing = (aim[h] * unit).sum(1)
    matching = (aim[v] * aim[h]).sum(1)
    closing = (drift[h, :2] * unit).sum(1) / 60
    near = np.exp(-gap / 600.0)
    base = np.c_[
        near,
        np.exp(-gap / 250.0),
        np.abs(dv[:, 2]) / 256,
        facing,
        matching,
        closing,
        near * matching,
        near * closing,
        near * facing,
        -(aim[v] * unit).sum(1),
    ]
    area = z["frame"]["map"].to_numpy()[z["g"]]
    sight = np.zeros((len(v), 10))
    plain = np.zeros((len(v), 4))
    aligned = np.zeros((len(v), 5, 6))
    flags = z["cue"]
    for arena in np.unique(area):
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        rows = np.where(area == arena)[0]
        free = np.zeros(len(x), bool)
        free[rows] = clear(scene, pos[rows], pos[rows] + drift[rows])
        common = np.where(area[v] == arena)[0]
        keys = np.arange(15)
        turn = np.tile([-60, -30, 0, 30, 60], 3)
        reach = np.repeat([250, 600, 1200], 5)
        for start in range(0, len(common), 3072):
            sel = common[start : start + 3072]
            a, b = v[sel], h[sel]
            phi = angle[a, None] + np.deg2rad(turn)
            delta = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], -1)
            targets = pos[a, None] + delta * reach[None, :, None]
            # Independent static and forward origins. Friendly bodies
            # occupying the endpoint are not treated as hard blockers.
            delta = targets - pos[b, None]
            heading = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - angle[b, None]
            aligned_h = np.exp(-np.abs((heading + np.pi) % (2 * np.pi) - np.pi) / 0.55)
            weight = aligned_h * np.exp(-np.abs(turn) / 45.0)
            plain[sel] = np.c_[weight.max(1), weight.mean(1), near[sel] * weight.max(1), (aligned_h > 0.6).mean(1)]
            probes = []
            for step in [0, 1]:
                visible = np.ones((len(sel), 15), bool)
                for player in [a, b]:
                    origin = pos[player] + step * drift[player]
                    if step:
                        visible &= free[player, None]
                    visible &= clear(scene, origin.repeat(15, axis=0), targets.reshape(-1, 3)).reshape(-1, 15)
                probes.append(visible)
            static, ahead = probes
            union = static | ahead
            opening = ahead & ~static
            sight[sel] = np.c_[
                static.mean(1),
                (static * weight).max(1),
                (static * weight).mean(1),
                ahead.mean(1),
                (ahead * weight).max(1),
                opening.mean(1),
                (opening * weight).max(1),
                near[sel] * (union * weight).max(1),
                union[:, keys % 5 == 2].mean(1),
                (static * (aligned_h > 0.6)).mean(1),
            ]
            sec_v = ((turn + 45) % 360 // 90).astype(int)
            sec_h = (((np.rad2deg(heading) + 45) % 360) // 90).astype(int)
            # Channel-wise bit sets retain simultaneity within bins.
            code = np.array([1, 2, 4, 8], np.uint8)
            for k, (first, second, shift) in enumerate(
                [(a, b, 0), (a, b, 1), (z["peer"][a], z["peer"][b], 0), (a, b, 2), (a, b, 3)]
            ):
                active = flags[first]
                other = flags[second]
                if shift == 2:
                    active = np.repeat(active[:, :, 2:], 2, axis=2)
                    other = np.repeat(other[:, :, 2:], 2, axis=2)
                if shift == 3:
                    other = np.roll(other, 2, axis=2)
                left = np.einsum("bcta,t->bca", active.astype(np.uint8), code)
                right = np.einsum("bcta,t->bca", other.astype(np.uint8), code)
                for ch in range(2):
                    both = left[:, ch, sec_v] & right[np.arange(len(b))[:, None], ch, (sec_h + int(shift == 1)) % 4]
                    overlap = both != 0
                    aligned[sel, k, 3 * ch : 3 * ch + 3] = np.c_[
                        overlap.any(1), (overlap * weight).max(1), (overlap * union * weight).max(1)
                    ]
        del mesh, scene, tri
    z.update(spacing=base, sight=sight, aligned=aligned, plain=plain)
    print("foot,gun", aligned[:, 0, [0, 3]].sum(0), flush=True)


def meanmax(x, index, count):
    return np.c_[np.add.reduceat(x, index, axis=0) / count[:, None], np.maximum.reduceat(x, index, axis=0)]


def choice(score, groups, start, size):
    raw = np.clip(1 / size[groups, None] + score, 0.005, 1.0)
    return raw / np.add.reduceat(raw, start, axis=0)[groups]


def records(z):
    g = z["g"]
    v, h = z["v"], z["h"]
    role = z["victim"][g] == z["slot"]
    target = role[v] & (z["helper"][g[v]] == z["slot"][h])
    np.testing.assert_array_equal(np.bincount(g, role), z["victim"] >= 0)
    np.testing.assert_array_equal(np.bincount(g[v], target), z["helper"] >= 0)
    z.update(role=role, target=target)


def projected(z):
    x = z["form_full"].astype(float)
    g = z["g"]
    n = z["size"]
    start = z["team_start"]
    avg = np.add.reduceat(x, start, axis=0) / n[:, None]
    pooled = np.c_[np.ones(len(n)), meanmax(x, start, n)]
    d = z["group"]
    folds = z["folds"]
    outcome = np.c_[z["victim"] >= 0, z["helper"] >= 0, z["late"], z["alive"], z["traded"]].astype(float)
    rates = ridge(pooled, outcome, n >= 2, d, folds, 90, True)
    damage = ridge(x - avg[g], (z["role"] - 1 / n[g])[:, None], outcome[g, 0] > 0, d[g], folds, 45)
    aided = ridge(x - avg[g], ((z["helper"][g] == z["slot"]) - 1 / n[g])[:, None], outcome[g, 1] > 0, d[g], folds, 45)
    z["outcomes"] = outcome[:, 1:]
    return {
        key: (
            np.clip(rates[key][:, 0], 0, 1)[g] * choice(damage[key], g, start, n)[:, 0],
            np.clip(rates[key][:, 1:], 0, 1)[g] * choice(aided[key], g, start, n),
        )
        for key in folds
    }


def forecast(z, key):
    v, h, g = z["v"], z["h"], z["g"]
    sizes = z["count"]
    start = z["start"]
    hcue = {
        "body": "timing",
        "static": "timing",
        "open": "timing",
        "cover": "timing",
        "wrong_cover": "timing",
        "motion": "motion",
        "wrong": "wrong",
        "old": "prior",
        "rotate": "rotate",
        "step": "step",
        "gun": "gun",
    }.get(key, "full")
    person = z["form_" + hcue].astype(float)
    base = z["spacing"]
    values = [base]
    if key == "open":
        values.append(z["plain"])
    elif key == "static":
        values.append(z["sight"][:, [0, 1, 2, 9]])
    elif key not in ("body", "motion"):
        values.append(z["sight"][z["wrong"]] if key == "wrong_cover" else z["sight"])
    which = {"paired": 0, "other_sector": 1, "wrong": 2, "old": 3, "delay": 4}
    if key in which:
        values.append(z["aligned"][:, which[key]])
    added = np.concatenate(values, 1)
    body = [4, 5, 7, 8, 9, 10, 11, 12, 13, 24, 25, 26, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43]
    helper = np.c_[person[h][:, body], person[h, 48:], added]
    mean = np.add.reduceat(helper, start, axis=0) / sizes[:, None]
    team = np.c_[np.ones(len(g)), person, meanmax(added, start, sizes)]
    group = z["group"][g]
    outcome = z["outcomes"]
    rates = ridge(team, outcome[g], z["role"], group, z["folds"], 80, True)
    target = z["target"] - 1 / sizes[v]
    ids = z["role"][v] & (outcome[g[v], 0] > 0)
    shares = ridge(helper - mean[v], target[:, None], ids, group[v], z["folds"], 30)
    answers = {}
    for split, r in rates.items():
        r = np.clip(r, 0, 1)
        r[:, 1:] = np.minimum(r[:, 1:], r[:, :1])
        allocation = choice(shares[split], v, start, sizes)
        answers[split] = (allocation * r[v], r)
        if key == "paired":
            simple = np.exp(-np.linalg.norm(z["past"][v, -1, :3] - z["past"][h, -1, :3], axis=1).astype(float) / 400)
            simple = simple / np.add.reduceat(simple, start)[v]
            z.setdefault("uniform", {})[split] = (r[v] / sizes[v, None], r)
            z.setdefault("close", {})[split] = (simple[:, None] * r[v], r)
    return answers


def distributions(z, split, proposed, data):
    n = len(z["r"])
    g, v, h = z["g"], z["v"], z["h"]
    a, b = z["slot"][v] % 5, z["slot"][h] % 5
    attack, direct = proposed[split]
    damage = z["victim"] >= 0
    vindex = z["victim"] % 5
    post = np.where(z["role"][v])[0]
    total = np.zeros((n, 5, 4))
    total[g, z["slot"] % 5] = direct
    bank = {"direct": dict(advance=total)}
    for name, output in data.items():
        q, _ = output[split]
        at = np.zeros_like(total)
        at[g[v[post]], b[post]] = q[post]
        pair = np.zeros((n, 25, 4))
        pair[g[v], 5 * a + b] = q * attack[v, None]
        forecast = pair.reshape(n, 5, 5, 4).sum(1)
        np.testing.assert_allclose(
            forecast.sum(1), np.add.reduceat(attack[:, None] * output[split][1], z["team_start"], axis=0)
        )
        bank[name] = dict(after=at, pair=pair, advance=forecast)
    y = z["helper"] % 5
    return bank, damage, vindex, y


def evaluate(z, split, data, proposed, rows):
    bank, damage, vindex, chosen = distributions(z, split, proposed, data)
    n = len(chosen)
    has = z["helper"] >= 0
    agents = z["frame"]
    labels = z["outcomes"] > 0
    all_rows = np.arange(n)
    for scope in ["after", "advance", "pair"]:
        use = damage if scope == "after" else np.ones(n, bool)
        target = chosen if scope != "pair" else chosen + 5 * vindex
        for k, task in enumerate(["reply", "late", "alive", "traded"]):
            y = labels[:, k]
            models = {key: options[scope][:, :, k] for key, options in bank.items() if scope in options}
            losses = {}
            for name, p in models.items():
                mass = p.sum(1)
                assert (mass <= 1.00001).all() and (p >= 0).all()
                true = np.where(y, p[all_rows, target], 1 - mass)
                losses[name] = dict(
                    brier=(p * p).sum(1) + (1 - mass) ** 2 + 1 - 2 * true,
                    rate=(mass - y) ** 2,
                    nll=-np.log(true.clip(min=1e-8)),
                    error=(target != p.argmax(1)).astype(float),
                )
            comparisons = [
                ("body", "cover"),
                ("cover", "single"),
                ("single", "paired"),
                ("body", "paired"),
                ("motion", "paired"),
                ("wrong", "paired"),
                ("old", "paired"),
            ]
            if scope == "advance":
                comparisons.extend([("direct", "paired"), ("direct", "cover")])
            if task == "reply":
                comparisons.extend(
                    [
                        ("wrong_cover", "cover"),
                        ("open", "cover"),
                        ("static", "cover"),
                        ("rotate", "single"),
                        ("step", "single"),
                        ("gun", "single"),
                        ("delay", "paired"),
                        ("other_sector", "paired"),
                        ("uniform", "paired"),
                        ("close", "paired"),
                    ]
                )
            for ref, name in comparisons:
                for metric, score in losses[name].items():
                    if metric != "brier" and (scope == "pair" or task != "reply" or split != "strict"):
                        continue
                    mask = use & has if metric == "error" else use
                    m = z["size"] >= 3
                    tests = {"all": mask}
                    if scope == "after" and task == "reply" and metric == "brier" and split == "strict":
                        tests["choice"] = mask & m
                        tests["quiet"] = mask & z["quiet"]
                    for subset, valid in tests.items():
                        a = losses[ref][metric][valid]
                        b = score[valid]
                        old, new = models[ref][valid], models[name][valid]
                        rec = dict(
                            scope=scope,
                            split=split,
                            task=task,
                            subset=subset,
                            metric=metric,
                            model=name,
                            ref=ref,
                            n=len(b),
                            events=y[valid].sum(),
                            old=a.mean(),
                            score=b.mean(),
                            gain=(a - b).mean(),
                            previous=((old.argmax(1) == target[valid]) & y[valid]).sum(),
                            correct=((new.argmax(1) == target[valid]) & y[valid]).sum(),
                            prior=old.sum(),
                            predicted=new.sum(),
                            **stats(agents.loc[valid], a - b),
                        )
                        rows.append(rec)
                        if metric == "brier" and scope == "after" and task == "reply" and subset == "all":
                            print(
                                "score",
                                split,
                                ref,
                                name,
                                rec["previous"],
                                rec["correct"],
                                *[round(rec[j], 7) for j in ("old", "score", "gain", "series_low", "series_high")],
                                flush=True,
                            )
            if task == "reply":
                calls(z, rows, models, split, scope, use, target, y)


def calls(z, rows, models, split, scope, use, target, y):
    # At an actual first wound use only the latest overlapping pause
    # when multiple past forecasts refer to that exact injury.
    ids = np.flatnonzero(use)
    side = 2 * z["r"] + z["side"]
    time = z["tick"] + (z["injury"] if scope == "after" else 0)
    sorted_ids = ids[np.lexsort((-z["tick"][ids], time[ids], side[ids]))]
    if scope == "after":
        distinct = np.r_[True, (np.diff(time[sorted_ids]) != 0) | (np.diff(side[sorted_ids]) != 0)]
        sorted_ids = sorted_ids[distinct]
    for name in ["body", "cover", "paired", "single", "wrong", "direct", "close"]:
        if name not in models:
            continue
        p = models[name]
        top = p.max(1)
        guess = p.argmax(1)
        correct = (guess == target) & y
        high = np.zeros(side.max() + 1)
        np.maximum.at(high, side[sorted_ids], top[sorted_ids])
        for level in (None, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
            cut = level if level else np.sort(high)[-100]
            if cut <= 0:
                continue
            idx = sorted_ids[top[sorted_ids] >= cut]
            selected = idx[np.unique(side[idx], return_index=True)[1]]
            if not len(selected):
                continue
            good = selected[correct[selected]]
            shot = good[z["shot_at"][good] < 999]
            offset = time - z["tick"]

            def seconds(key, names, offset=offset):
                return np.median(z[key][names] - offset[names]) / 64 if len(names) else np.nan

            rec = dict(
                scope=scope,
                task="reply",
                metric="call" if level else "budget",
                split=split,
                model=name,
                threshold=cut,
                n=len(selected),
                events=len(good),
                predicted=top[selected].sum(),
                false=len(selected) - len(good),
                other=(y[selected] & ~correct[selected]).sum(),
                absent=(~y[selected]).sum(),
                shot=seconds("shot_at", shot),
                damage=seconds("reply", good),
                late=z["late"][good].sum(),
                alive=z["alive"][good].sum(),
                traded=z["traded"][good].sum(),
                previous_contact=z["active"][good].sum(),
                live_victim=(z["v_dead"][good] == 999).sum(),
                target_wait=((z["reply"][good] - offset[good]) >= 64).sum(),
                injury=seconds("injury", good),
            )
            rows.append(rec)
            if not level and split == "strict":
                print(
                    "budget",
                    scope,
                    name,
                    len(good),
                    round(rec["predicted"], 2),
                    rec["late"],
                    rec["alive"],
                    rec["traded"],
                    flush=True,
                )
                if name == "paired" and scope == "after":
                    for reason, flag in (
                        ("traded", correct & z["traded"] & z["late"]),
                        ("saved", correct & z["alive"] & (z["v_dead"] == 999) & z["late"]),
                        ("wrong", ~correct & y),
                        ("none", ~y),
                    ):
                        found = selected[flag[selected]]
                        if len(found) == 0:
                            continue
                        k = found[top[found].argmax()]
                        h = z["frame"].iloc[k]
                        print(
                            "example",
                            reason,
                            h.demo,
                            h["round"],
                            z["r"][k],
                            z["tick"][k],
                            "source_victim",
                            slot(z["source"][k]),
                            slot(z["victim"][k]),
                            "candidate",
                            slot(5 * z["side"][k] + guess[k]),
                            "other",
                            slot(z["helper"][k]) if y[k] else "-",
                            "body_cover_paired",
                            *[round(models[m][k, guess[k]], 4) for m in ("body", "cover", "paired")],
                            "injury_shot_reply_v_end_h_end_s_end",
                            *[z[key][k] for key in ("injury", "shot_at", "reply", "v_dead", "h_dead", "s_dead")],
                            flush=True,
                        )


def main():
    z = initialize()
    records(z)
    pairspace(z)
    proposed = projected(z)
    frames = (
        "motion",
        "body",
        "cover",
        "wrong_cover",
        "paired",
        "single",
        "wrong",
        "old",
        "delay",
        "other_sector",
        "step",
        "gun",
        "rotate",
        "static",
        "open",
    )
    data = {name: forecast(z, name) for name in frames}
    data.update(uniform=z["uniform"], close=z["close"])
    rows = []
    for split in z["folds"]:
        evaluate(z, split, data, proposed, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "citrinecue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
