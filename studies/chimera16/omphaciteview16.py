"""Omphacite. How early is a newly encountered rival near the crosshair?

Development only. Retain the first single-rival screen for each player
and round after an empty screen 16 ticks earlier, among Aragonite's +64
preplant firearm wound snapshots. Repeat separately at +128. Each reading
is conditional on surviving to this eligible opportunity. It is not the
first encounter in the round. Both ages may share rounds and fights.

Anonymous screens use Jadeite's scope-aware camera, flash gate and static
head or chest visibility with smoke check. Centering uses the horizontal
offset of that one estimated visible rival. The prior-yaw control uses
the same current bearing against the listener's old yaw, never an unseen
enemy's position. The displaced control rotates current yaw by +/-20
degrees using a fixed seeded random sign. Teammate screens are anonymous
counts. Exploratory Reports adds agreement of coarse 3D friendly
contact bearings. Rotate displaces allies' reports by 45 degrees. Gaze
substitutes friendly view direction within that screen-positive set.
Ready projects the same focal report against every live teammate's gaze
without teammate screen flags or reports. Old uses those teammates'
earlier gaze angles at current positions. Silent excludes recent firing
by any currently live teammate in addition to the Quiet rule.
Matching that contact to a teammate's view or a later injury or
death is retrospective spectator review only. No inference of actual
perception, communication, intent or causal benefit.

Primary contrast is Center vs Action for a shot in the next 16 ticks
among quiet players (+64), controlling for recent firing, injury, motion,
equipment, teammate activity, numbers and round time. Quiet excludes
any own firearm discharge or enemy gun damage sustained during the last
32 ticks through the reading. Separate the +64 quiet subset with no
screen eight ticks earlier. Latencies measure time since the snapshot,
not perception. Hits, kills, support and trades track this particular
rival. Support means another teammate damages the rival within 64 ticks.
Follow requires a teammate hit strictly after the listener fires. Late
requires one more than eight ticks after the listener's first shot. Trade means this
rival kills the listener within 64 ticks and a teammate kills that rival
later by tick 96 from the initial reading. All are gun events. No later
action, death or active round is required to qualify.

Fit all opportunities, scoring first per side per round and first per
round separately as sensitivity checks. Lower slot wins ties. A win
refit takes only one first case per round for training and test. For strict
folds, Stage adds probabilities of a shot by 16, hit by 32, surviving
kill, death to this rival, support, follow and team gun kill of this
rival by 64 to Reports. Inner training predictions use four series
groups within each outer training sample. Strict excludes event, both teams
and map. Teams permits the map. Maps excludes map alone. Train-only
scales and Tantalite ridge 300. Positive gain is reference minus new
Brier. Paired series resampling, 5000 draws holding predictions fixed.
Calls use one earliest qualifying reading per round, highest score on
ties, with median seconds to event on hits. Exploratory, overlapping
landmarks and many secondary endpoints. Replay examples use absolute
tick, one-based side slot, tick offsets at 64 Hz.
"""

import numpy as np
import pandas as pd
from jadeiteview16 import OUT, bank_read, bootstrap, first, folds, frame, load, logits, norm, scale, window, wrap
from scipy.special import expit
from scoroditevalue16 import sight

FILE = OUT / "omphaciteview.csv"


def events(raw, r, tick, i, target, loss):
    n = len(r)
    a, e = window(raw, r, tick, 96)
    _, moment, src, dst, gun, kind, hp = e.T
    lag = moment - tick[a]

    def onset(flag):
        out = np.full(n, 999)
        np.minimum.at(out, a[flag], lag[flag])
        return out

    opp = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
    hurt = opp & (kind == 0) & (hp > 0)
    kill = opp & (kind == 1)
    me = src == i[a]
    mate = (src >= 0) & (src // 5 == i[a] // 5) & ~me
    them = dst == target[a]
    shot = onset(me & (gun == 1) & (kind == 2))
    hit = onset(me & them & hurt)
    own = onset(me & them & kill)
    damage = onset(mate & them & hurt)
    follow = onset(mate & them & hurt & (lag > shot[a]))
    late = onset(mate & them & hurt & (lag > shot[a] + 8))
    death = onset((src == target[a]) & (dst == i[a]) & kill)
    paid = onset(mate & them & kill)
    trade = (death <= 64) & (paid > death) & (paid <= 96)
    assert (loss[death <= 96] == death[death <= 96]).all()
    y = dict(
        fire8=shot <= 8,
        fire16=shot <= 16,
        fire32=shot <= 32,
        hit32=hit <= 32,
        kill64=own <= 64,
        safe=(own <= 64) & (loss > 64),
        loss64=loss <= 64,
        down=death <= 64,
        support=damage <= 64,
        follow=follow <= 64,
        late=late <= 64,
        teamkill=np.minimum(own, paid) <= 64,
        trade=trade,
    )
    return y, dict(shot=shot, hit=hit, own=own, damage=damage, paid=paid, death=death, loss=loss)


def select(z, age):
    ids = np.flatnonzero(z["age"] == age)

    def screens(j):
        p = z["x"][ids, j]
        return z["seen"][ids, j] & frame(p, p[:, :, 10] > 0)[1] & (p[:, :, 14, None] <= 0)

    now, old = screens(0), screens(1)
    row, i = np.where((now.sum(2) == 1) & ~old.any(2))
    u = ids[row]
    key = z["r"][u] * 10 + i
    ix = np.lexsort((z["tick"][u], key))
    pick = ix[np.unique(key[ix], return_index=True)[1]]
    return u[pick], i[pick], now[row[pick]], old[row[pick]]


def reports(cur, prev, now, i, mates, fire):
    """Match anonymous coarse reported directions, never actual distances.

    Each friendly screen reports the rival nearest horizontal center. Keep
    only that angle to the chest quantized on a five-degree yaw/pitch grid.
    Ask whether two rays pass through the same rough region in front of
    both observers. Project the focal ray 128 to 2048 units. For each
    probe measure the smallest angular discrepancy of teammates' reports
    at ranges 64 to 3072 units. Report agreement does not establish a
    common enemy. Compare to teammate gaze alone and displaced reports.
    """
    w = np.arange(len(i))
    eye = cur[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * cur[:, :, 11]
    body = cur[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * cur[:, :, 11]
    gap = body[:, None] - eye[:, :, None]
    yaw = np.rad2deg(np.arctan2(gap[..., 1], gap[..., 0]))
    pitch = np.rad2deg(np.arctan2(gap[..., 2], norm(gap[..., :2])))
    active = mates & now.any(2)
    ally = mates | (np.arange(10)[None, :] == i[:, None])
    visible = now & ally[:, :, None]
    ix = np.argmin(np.where(visible, abs(wrap(yaw - cur[:, :, None, 3])), np.inf), axis=2)

    def coarse(a):
        return np.where(visible.any(2), np.rint(np.take_along_axis(a, ix[:, :, None], 2)[:, :, 0] / 5) * 5, 0)

    yy = coarse(yaw)
    pp = coarse(pitch)

    def ray(az, el):
        a, e = np.deg2rad(az), np.deg2rad(el)
        return np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], axis=-1)

    probes = np.array([128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
    points = eye[w, i, None] + ray(yy, pp)[w, i, None] * probes[None, :, None]
    delta = points[:, None] - eye[:, :, None]
    distance = norm(delta)
    valid = (distance >= 64) & (distance <= 3072)
    unit = delta / distance.clip(min=1)[..., None]

    def compare(v, eligible=active):
        usable = valid & eligible[:, :, None]
        cos = (unit * v[:, :, None]).sum(-1)
        err = np.rad2deg(np.arccos(np.where(usable, cos, -1).max(-1).clip(-1, 1)))
        lock = err <= 8
        x = np.c_[lock.any(1), (lock & fire).any(1), np.maximum(0, 1 - err.min(1) / 16)]
        return x, lock.any(1)

    support, agree = compare(ray(yy, pp))
    control, _ = compare(ray(yy + np.random.default_rng(123).choice([-45, 45], yy.shape), pp))
    gaze, _ = compare(ray(cur[:, :, 3], -cur[:, :, 4]))
    ready, _ = compare(ray(cur[:, :, 3], -cur[:, :, 4]), mates)
    old, _ = compare(ray(prev[:, :, 3], -prev[:, :, 4]), mates)
    return dict(reports=support, rotate=control, gaze=gaze, ready=ready, old=old), agree


def assemble(z, d, b, raw, fall, age):
    u, i, now, old = select(z, age)
    w = np.arange(len(i))
    side = i // 5
    cur = z["x"][u, 0]
    prev = z["x"][u, 1]
    here = cur[w, i]
    past = prev[w, i]
    target = now[w, i].argmax(1)
    live = z["live"][u]
    assert live[w, i].all() and (target // 5 != side).all()
    r, tick = z["r"][u], z["tick"][u]
    y, delays = events(raw, r, tick, i, target, fall[r, i] - tick)
    y["win"] = z["win"][u] != side
    mates = live & (np.arange(10)[None, :] // 5 == side[:, None]) & (np.arange(10)[None, :] != i[:, None])
    dist = norm(cur[:, :, :3] - here[:, None, :3])
    dist[~mates] = np.inf
    act = z["activity"][u]
    fire = act[:, :, 0] < 32
    hurt = act[:, :, 2] < 32
    quiet = ~fire[w, i] & ~hurt[w, i]
    gap = cur[w, target, :2] - here[:, :2]
    bearing = np.rad2deg(np.arctan2(gap[:, 1], gap[:, 0]))
    offset = abs(wrap(bearing - here[:, 3]))
    old_offset = abs(wrap(bearing - past[:, 3]))
    wrong = abs(wrap(bearing - here[:, 3] + np.random.default_rng(16).choice([-20, 20], len(i))))
    speed = norm(here[:, :2] - past[:, :2]) * 4
    turn = abs(wrap(here[:, 3] - past[:, 3]))
    own = mates.sum(1) + 1
    other = live.sum(1) - own

    def total(v):
        return (mates * v).sum(1)

    seen = now.any(2)
    shared = (now[w[:, None], np.arange(10)[None, :], target[:, None]] & mates).any(1)
    peer = total(seen) > 0
    mutual = now[w, target, i]
    hp = here[:, 5]
    gear = here[:, 7]
    base = np.c_[
        side,
        z["sec"][u],
        own,
        other,
        hp,
        here[:, 6],
        gear,
        here[:, 8],
        here[:, 9] > 0,
        here[:, 10] > 0,
        here[:, 11],
        total(cur[:, :, 5]),
        total(cur[:, :, 7]),
        dist.min(1).clip(max=1800),
    ]
    action = np.c_[
        base,
        fire[w, i],
        hurt[w, i],
        act[w, i, 0].clip(max=64),
        act[w, i, 2].clip(max=64),
        total(fire),
        total(hurt),
        speed,
        turn.clip(max=80),
        speed > 90,
        turn > 10,
    ]

    def aim(x):
        return np.c_[x.clip(max=30), x <= 2, x <= 5, x > 15]

    center = np.c_[action, aim(offset)]
    designs = dict(
        base=base,
        action=action,
        prior=np.c_[action, aim(old_offset)],
        wrong=np.c_[action, aim(wrong)],
        center=center,
        stale=np.c_[center, total(old.any(2)), total(old.any(2) & fire)],
        allies=np.c_[center, total(seen), total(seen & fire)],
    )
    updates, agree = reports(cur, prev, now, i, mates, fire)
    for k, v in updates.items():
        initial = "center" if k in ("ready", "old") else "allies"
        designs[k] = np.c_[designs[initial], v]

    def unique(keys):
        p = np.lexsort((i, tick, keys))
        take = p[np.unique(keys[p], return_index=True)[1]]
        return np.isin(w, take)

    masks = dict(
        all=r >= 0,
        quiet=quiet,
        busy=~quiet,
        side_first=unique(2 * r + side),
        round_first=unique(r),
        cold=quiet & (i != z["i"][u]) & (i != z["j"][u]),
        ct=quiet & (side == 1),
        t=quiet & (side == 0),
        moving=quiet & (speed > 90),
        turning=quiet & (turn > 10),
        steady=quiet & (turn <= 10),
    )
    masks.update(
        silent=quiet & (total(fire) == 0),
        agree=quiet & agree,
        disagree=quiet & peer & ~agree,
        agree_no_fire=quiet & agree & (total(fire) == 0),
        disagree_no_fire=quiet & peer & ~agree & (total(fire) == 0),
    )
    if age == 64:
        slot = np.searchsorted(b["off"], 56)
        assert b["off"][slot] == 56
        mid = b["x"][z["ix"][u], slot]
        meta = d.iloc[r].reset_index(drop=True)
        meta["seconds"] = z["sec"][u] - 8 / 64
        rays = sight(dict(cur=mid, live=mid[:, :, 5] > 0, frame=meta))
        middle = (rays & frame(mid, mid[:, :, 10] > 0)[1] & (mid[:, :, 14, None] <= 0))[w, i].any(1)
        masks.update(fresh8=quiet & ~middle, earlier=quiet & middle)
    for k in ("quiet", "fresh8", "earlier", "busy"):
        if k in masks:
            m = masks[k]
            masks.update(
                {
                    k + "_" + name: m & cond
                    for name, cond in dict(
                        center=offset <= 5,
                        edge=offset > 15,
                        support=peer,
                        lone=~peer,
                        shared=shared,
                        other=peer & ~shared,
                        mutual=mutual,
                    ).items()
                }
            )
    t = dict(
        i=i,
        r=r,
        tick=tick,
        side=side,
        offset=offset,
        old_offset=old_offset,
        shared=shared,
        mutual=mutual,
        peer=peer,
        agree=agree,
        **delays,
    )
    print("age", age, "n", len(i), "quiet", quiet.sum(), "rounds", len(np.unique(r)), flush=True)
    return t, y, designs, masks


def stage(x, y, ids, tr, te, series, outer):
    """Stack action forecasts on direct win inputs using series crossfit."""
    branch = np.zeros((len(y), len(ids)))
    branch[te] = outer[te][:, ids]
    labels = y[:, ids]
    for b in np.unique(series[tr]):
        l = tr & (series != b)
        r = tr & (series == b)
        assert l.any() and r.any()
        v, z = scale(x, l, r)
        branch[r] = expit(z @ logits(v, labels[l], steps=18))
    v, z = scale(np.c_[x, branch], tr, te)
    return expit(z @ logits(v, y[tr, -1:], steps=18)).ravel()


def fit(x, y, group, cv, series, ids, first_round, strict):
    p = {k: np.full_like(y, np.nan) for k in x}
    stacked = np.full(len(y), np.nan)
    repeated = {k: np.full(len(y), np.nan) for k in ("action", "center", "allies", "reports")}
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(p["base"][te]).all()
        for k, m in x.items():
            v, z = scale(m, tr, te)
            p[k][te] = expit(z @ logits(v, y[tr], steps=18))
        if strict:
            stacked[te] = stage(x["reports"], y, ids, tr, te, series, p["reports"])
        for k, val in repeated.items():
            learn = tr & first_round
            v, z = scale(x[k], learn, te)
            val[te] = expit(z @ logits(v, y[learn, -1:], steps=18)).ravel()
    assert all(np.isfinite(q).all() for q in (*p.values(), *repeated.values()))
    if strict:
        assert np.isfinite(stacked).all()
    return p, stacked, repeated


def win_scores(rows, d, age, split, t, y, masks, p, stacked, repeated):
    def score(kind, name, q, base, model, ref):
        m = masks[name]
        ci = bootstrap(d, t["r"][m])
        loss = (q[m] - y["win"][m]) ** 2
        old = (base[m] - y["win"][m]) ** 2
        rows.append(
            dict(
                kind=kind,
                age=age,
                split=split,
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(t["r"][m])),
                target="win",
                model=model,
                ref=ref,
                score=loss.mean(),
                base=old.mean(),
                pred=q[m].mean(),
                observed=y["win"][m].mean(),
                **ci(old - loss),
            )
        )

    for model, ref in (("center", "action"), ("allies", "center"), ("reports", "allies"), ("reports", "action")):
        score("refit", "round_first", repeated[model], repeated[ref], model, ref)
    if split == "strict":
        for scope in ("all", "round_first", "quiet", "side_first"):
            score("stage", scope, stacked, p["reports"][:, -1], "stage", "reports")


def calls(rows, d, t, y, masks, p, age):
    for outcome, model, field, cuts in (
        ("fire16", "center", "shot", [0.35, 0.5, 0.6, 0.7]),
        ("hit32", "center", "hit", [0.2, 0.35, 0.5]),
        ("support", "allies", "damage", [0.10, 0.20, 0.35]),
        ("support", "reports", "damage", [0.20, 0.35, 0.50]),
    ):
        j = list(y).index(outcome)
        q = p[model][:, j]
        mask = masks["quiet"]
        r = t["r"]
        for cut in cuts:
            idx = first(r, t["tick"], q, mask & (q >= cut))
            if not len(idx):
                continue
            hit = idx[y[outcome][idx]]
            rows.append(
                dict(
                    kind="call",
                    age=age,
                    split="strict",
                    scope="quiet",
                    model=model,
                    target=outcome,
                    cut=cut,
                    rounds=len(np.unique(r[mask])),
                    n=len(idx),
                    hits=len(hit),
                    miss=len(idx) - len(hit),
                    observed=len(hit) / len(idx),
                    pred=q[idx].mean(),
                    lead=np.median(t[field][hit]) / 64 if len(hit) else np.nan,
                    win=y["win"][idx].sum(),
                )
            )
            if age != 64 or model == "allies" or (outcome, cut) not in (("fire16", 0.5), ("support", 0.2)):
                continue
            for label, select in dict(hit=y[outcome], miss=~y[outcome]).items():
                sub = idx[select[idx]]
                if not len(sub):
                    continue
                k = sub[np.argmax(q[sub])]
                ex = d.iloc[r[k]]
                print(
                    "replay",
                    outcome,
                    label,
                    ex.pair,
                    ex["map"],
                    ex["round"],
                    int(t["tick"][k]),
                    "CT" if t["side"][k] else "T",
                    t["i"][k] % 5 + 1,
                    {key: round(float(val[k, j]), 4) for key, val in p.items()},
                    {key: round(float(val[k]), 2) for key, val in t.items() if key not in ("r", "tick", "i", "side")},
                    "win",
                    int(y["win"][k]),
                    flush=True,
                )


def evaluate(rows, d, age, split, t, y, truth, masks, p):
    if split == "strict":
        calls(rows, d, t, y, masks, p, age)
    errors = {key: (val - truth) ** 2 for key, val in p.items()}
    print(age, split, {k: round(float(v[masks["quiet"], 1].mean()), 6) for k, v in errors.items()}, flush=True)
    comparisons = (
        ("action", "base"),
        ("center", "action"),
        ("center", "prior"),
        ("center", "wrong"),
        ("allies", "center"),
        ("allies", "stale"),
        ("reports", "allies"),
        ("reports", "rotate"),
        ("reports", "gaze"),
        ("ready", "center"),
        ("ready", "old"),
        ("reports", "ready"),
        ("gaze", "allies"),
    )
    for scope, m in masks.items():
        n = int(m.sum())
        if not n:
            continue
        meta = dict(age=age, split=split, scope=scope, n=n, rounds=len(np.unique(t["r"][m])))
        if split == "strict":
            shot = t["shot"][m]
            rows.append(
                dict(
                    kind="groups",
                    **meta,
                    **{k: int(v[m].sum()) for k, v in y.items()},
                    seen_back=t["mutual"][m].sum(),
                    shared=t["shared"][m].sum(),
                    peer=t["peer"][m].sum(),
                    dead_first=((t["loss"][m] < shot) & (t["loss"][m] <= 32)).sum(),
                    lead=np.median(shot[shot <= 32]) / 64 if (shot <= 32).any() else np.nan,
                )
            )
        if n < 25 or scope not in (
            "quiet",
            "silent",
            "all",
            "side_first",
            "round_first",
            "cold",
            "busy",
            "fresh8",
            "earlier",
            "moving",
            "turning",
            "steady",
            "ct",
            "t",
        ):
            continue
        if split != "strict" and scope not in ("quiet", "all", "round_first"):
            continue
        ci = bootstrap(d, t["r"][m])
        for model, ref in comparisons:
            if scope not in ("all", "quiet", "silent", "fresh8", "round_first") and (model, ref) not in (
                ("center", "action"),
                ("allies", "center"),
            ):
                continue
            for j, key in enumerate(y):
                if scope not in ("all", "quiet") and key not in (
                    "fire16",
                    "hit32",
                    "safe",
                    "support",
                    "follow",
                    "late",
                    "win",
                ):
                    continue
                if (model in ("reports", "ready", "gaze") or ref == "stale") and key not in (
                    "support",
                    "follow",
                    "late",
                    "teamkill",
                    "win",
                ):
                    continue
                if (model == "action" or ref in ("prior", "wrong")) and key not in ("fire16", "hit32", "safe", "win"):
                    continue
                if scope in ("silent", "fresh8", "round_first") and ref in (
                    "prior",
                    "wrong",
                    "gaze",
                    "old",
                    "ready",
                    "rotate",
                    "base",
                    "stale",
                ):
                    continue
                loss = errors[model][m, j]
                base = errors[ref][m, j]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        target=key,
                        model=model,
                        ref=ref,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=p[model][m, j].mean(),
                        observed=truth[m, j].mean(),
                        **ci(base - loss),
                    )
                )


def main():
    d, _, b, raw, fall = load()
    z = bank_read()
    rows = []
    for age in (64, 128):
        t, y, x, masks = assemble(z, d, b, raw, fall, age)
        group, plan = folds(d, t["r"])
        truth = np.column_stack(list(y.values())).astype(float)
        for split, cv in plan.items():
            series = pd.factorize(d.series.iloc[t["r"]])[0] % 4
            ids = [list(y).index(k) for k in ("fire16", "hit32", "safe", "down", "support", "follow", "teamkill")]
            p, stacked, repeated = fit(x, truth, group, cv, series, ids, masks["round_first"], split == "strict")
            win_scores(rows, d, age, split, t, y, masks, p, stacked, repeated)
            evaluate(rows, d, age, split, t, y, truth, masks, p)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
