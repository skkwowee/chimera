"""Yarrowbay. What does Xylia's first discharge tell the spectator?

Offline development only. Build six anonymous shards in sequence using
arguments 0 2, 2 4 and 4 6. Run without arguments to audit cached events.
Reproduce Xylia's 875 strict Fire calls. The selected opponent on the
deck is a forecast, not a required part of its fire label. Compare that
ring with the sampled opponent of Xylia's first new geometric line.
Treat a shot in the following 32 ticks, including the sample, before or
tied with incoming damage as Fires first. The impact remains the original
forecast cutoff. All shot geometry below is retrospective.

Check gun weapon_fire against fire_bullets at identical actor and tick.
No bullet_impact endpoints were found. Origin and pitch/yaw are firing
pose only. Use the smallest angular error to a living opponent's head or
torso point at tick -1, adjusting for crouch. A compatible shot is within
8 degrees and 64 units of that point. Near requires the sampled opponent
to have the smallest angle of all enemies and pass both cutoffs. Raw
drops nearest, Tight halves both tolerances, Other names another compatible
opponent, Multiple counts two or more compatible enemies. Ring uses the
forecast opponent. Head uses the previous view angles, End uses end-tick
opponent poses, Yaw is mean agreement after +/-15 degree yaw rotations.
Intervals resample whole series for Near rate minus Yaw. No reconstruction
of spread, walls, smoke, hitboxes, intent or perception at shot time.

Outside excludes both original duel participants. Outside_unique takes
one outside observation per actor and discharge tick, earliest injury.
Quiet means no own gunshot in the 32 ticks before sampled contact.
Earlier counts use that same 32-tick interval. Fresh means no incoming
HP or personal shot in that period and at least eight ticks to fire.
Clean keeps no-damage discharges with available matches and a living
opponent. Between covers HP to the opponent since the sample and before
the discharge. Ring_named requires a forecast and observed match plus
a compatible shot. Ready_unique excludes multiple compatible enemies. Same counts firearm HP
damage to the sampled opponent at the first shot tick. Different counts
damage only to another opponent then. Name_after and Other_after count
damage at +1..32 from that shot. Name_half includes the shot tick as well.
Evidence is Same or Near without damage only to another player.
The deck denominator includes calls with no actual contact or no fire.

Exploratory refit at the end of the first shot. Outside Fires first with
no same-tick damage dealt, previous live poses and a matched shot. Predict
a hit on the sampled opponent in the next 32 ticks. Pose uses previous
angles, gun characteristics, recent contact and timing. Actual adds
the matched direction and compatibility. Rotated adds yaw-shifted matches
instead. Positive gain lowers Brier. Panels overlap, intervals resample
series with held predictions fixed. Anonymous repeat observations stay local.
"""

import sys

import numpy as np
import pandas as pd
from bulletpose16 import FIELDS
from cedarview16 import first
from fireclock16 import GUNS, OUT, DemoParser, sources
from history16 import development
from quincecue16 import odds
from salalbank16 import FILE
from teakcue16 import stats
from xylialabel16 import LABEL

POSE = ["X", "Y", "Z", "yaw", "pitch", "health", "duck_amount"]
COUNT = 6


def build():
    with np.load(FILE) as f:
        t = {k: f[k] for k in ("e", "r", "clock", "order", "live", "roles")}
    with np.load(LABEL) as f:
        v = dict(f)
    np.testing.assert_array_equal(t["e"], v["e"])
    u, l = np.where(v["opp"] < 5)
    opp = v["opp"][u, l] + 5 * (l < 5)
    i = t["order"][u, l]
    j = t["order"][u, opp]
    assert (i // 5 != j // 5).all()
    return dict(
        t=t,
        v=v,
        u=u,
        l=l,
        r=t["r"][u],
        i=i,
        j=j,
        opp=opp,
        view=t["clock"][u] + v["dt"][u, l],
        fire=v["fire"][u, l],
        turn=v["turn"][u, l],
        side=v["status"][u, l],
    )


def parse(path, key, d, ticks, actors):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    parser = DemoParser(str(path))
    ev = dict(parser.parse_events(["fire_bullets", "weapon_fire", "bullet_impact"]))
    gun = ev["weapon_fire"]
    gun = gun[gun.weapon.str.removeprefix("weapon_").isin(GUNS)]
    cols = ["tick", "user_steamid"]
    bullets = ev["fire_bullets"].merge(gun[cols].drop_duplicates(), on=cols, how="inner")
    bullets = bullets.dropna(subset=FIELDS[:9])
    counts = np.array([len(gun), len(bullets), len(ev.get("bullet_impact", []))])
    roster = parser.parse_ticks(["team_num", *POSE], ticks=np.unique(np.r_[bounds[:, 0], ticks - 1, ticks]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert roster.index.is_unique
    players = {}
    for t in np.unique(bounds[d["round"].to_numpy() - 1, 0]):
        at = roster.loc[t]
        ids = [sorted(at.index[(at.health > 0) & (at.team_num == s)]) for s in (2, 3)]
        assert list(map(len, ids)) == [5, 5]
        players[t] = ids[0] + ids[1]
    start = bounds[d["round"].to_numpy() - 1, 0]
    ids = np.array([players[q] for q in start], np.uint64)
    uid = ids[np.arange(len(ticks)), actors].astype(str)
    rows = pd.MultiIndex.from_arrays([ticks, uid])
    for x in (gun, bullets):
        x["user_steamid"] = x["user_steamid"].astype(str)
    has = rows.isin(gun.set_index(cols).index)
    assert has.all(), (key, has.sum(), len(has))
    bullet = bullets.drop_duplicates(cols).set_index(cols).reindex(rows)[FIELDS[:9]].to_numpy("f")
    state = []
    for lag in (1, 0):
        p = pd.MultiIndex.from_arrays([np.repeat(ticks - lag, 10), ids.ravel()])
        state.append(roster.reindex(p)[POSE].fillna(0).to_numpy("f").reshape(len(ticks), 10, -1))
    return dict(bullet=bullet, pose=np.stack(state, 1), counts=counts[None])


def path(k):
    return OUT / f"yarrowbaycue-{k}-local.npz"


def cache(d, z, lo, hi):
    r = z["r"]
    name = d.series.astype(str) + "/" + d.demo
    ids = d.iloc[r].reset_index(drop=True)
    groups = ids.groupby(name.iloc[r].to_numpy(), sort=True).indices
    lookup = {name: p for p, name in sources() if name in groups}
    assert len(groups) == len(lookup) == 83
    for part in range(lo, hi):
        if path(part).exists():
            continue
        bank = []
        for name, ix in list(groups.items())[part::COUNT]:
            ix = ix[z["fire"][ix] < 999]
            tick = z["view"][ix] + z["fire"][ix]
            result = parse(lookup[name], name.replace("/", "_"), ids.iloc[ix], tick, z["i"][ix])
            bank.append(dict(index=ix, tick=tick, **result))
            print(part, len(bank), len(ix), result["counts"][0], flush=True)
        np.savez(path(part), **{k: np.concatenate([p[k] for p in bank]) for k in bank[0]})


def deck(z):
    t = z["t"]
    v = z["v"]
    n = len(t["r"])
    with np.load(OUT / "xyliareact-strict-joint-local.npz") as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        np.testing.assert_array_equal(t["e"], f["e"])
        x = f["pred"][:, 541:].reshape(n, 10, 40).astype(float)
    named = x[:, :, :30].reshape(n, 10, 5, 3, 2).sum((3, 4))
    ring = named.argmax(2) + 5 * (np.arange(10) < 5)
    away = t["live"] & ~t["roles"][:, :, :2].any(2)
    ok = away & v["ok"].reshape(n, 10, 5).any(2)
    p = x[:, :, 31] * ok
    a = p.argmax(1)
    best = p.max(1)
    b = np.flatnonzero(best >= 0.40)
    take = b[first(t["r"][b], t["clock"][b], best[b])]
    hit = take[v["turn"][take, a[take]] == 0]
    assert (len(take), len(hit)) == (875, 439)
    chosen = np.zeros_like(p, bool)
    chosen[take, a[take]] = True
    u, l = z["u"], z["l"]
    selection = chosen[u, l]
    print("deck", len(take), selection.sum(), len(hit), "first", np.mean(best[take]), flush=True)
    z.update(
        ring=t["order"][u, ring[u, l]],
        score=p[u, l],
        selected=selection,
        away=away[u, l],
        ncall=len(take),
        call_score=best[take].mean(),
        lead=v["dt"][u, l],
    )


def load(z):
    index = []
    for k in range(COUNT):
        with np.load(path(k)) as f:
            index.append(dict(f))
    p = {k: np.concatenate([d[k] for d in index]) for k in index[0]}
    ix = p["index"]
    np.testing.assert_array_equal(np.sort(ix), np.flatnonzero(z["fire"] < 999))
    np.testing.assert_array_equal(p["tick"], z["view"][ix] + z["fire"][ix])
    assert p["counts"].shape == (83, 3)
    n = len(z["r"])
    pose = np.zeros((n, 2, 10, len(POSE)), "f")
    pose[ix] = p["pose"]
    bullet = np.full((n, 9), np.nan)
    bullet[ix] = p["bullet"]
    z.update(pose=pose, bullet=bullet, covered=np.isfinite(bullet).all(1), counts=p["counts"].sum(0))


def match(pose, i, origin, pitch, yaw):
    # Angle to either the crouch-adjusted head or torso point.
    pitch = np.deg2rad(pitch)
    yaw = np.deg2rad(yaw)
    v = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    live = (pose[:, :, 5] > 0) & (np.arange(10) // 5 != i[:, None] // 5)
    dp = pose[:, :, :3] - origin[:, None]
    crouch = pose[:, :, 6]
    angle = np.full_like(crouch, 999, dtype=float)
    error = angle.copy()
    for height in (64 - 18 * crouch, 45 - 14 * crouch):
        x = dp.copy()
        x[:, :, 2] += height
        d = np.linalg.norm(x, axis=2).clip(min=1)
        cos = (x * v[:, None]).sum(2) / d
        theta = np.arccos(cos.clip(-1, 1))
        deg = np.degrees(theta)
        ok = (angle > deg) & live
        angle[ok] = deg[ok]
        error[ok] = (np.sin(theta) * d)[ok]
    return angle, error


def alignment(z):
    x = z["pose"][:, 0]
    i, j = z["i"], z["j"]
    q = np.arange(len(i))
    bullet = z["bullet"]
    name = z["ring"]
    alive = x[q, j, 5] > 0
    actor = x[q, i]
    pre = actor[:, :3].copy()
    pre[:, 2] += 64 - 18 * actor[:, 6]
    z.update(alive=alive, live_self=actor[:, 5] > 0, origin_error=np.linalg.norm(pre - bullet[:, :3], axis=1))

    def run(pose, key, origin, pitch, yaw):
        angle, error = match(pose, i, origin, pitch, yaw)
        sort = angle.argsort(1, kind="stable")
        who = sort[:, 0]
        active = (angle <= 8) & (error <= 64) & z["covered"][:, None]
        best = np.where(active[q, who], who, -1)
        z[key] = best == j
        if key == "head":
            z.update(pre_focus=np.exp(-angle[q, j] / 4), pre_near=np.exp(-error[q, j] / 40))
        if key == "near":
            z.update(
                named_angle=angle[q, j],
                named_error=error[q, j],
                best=best,
                rival=(best >= 0) & (best != j),
                second=angle[q, sort[:, 1]],
                raw=active[q, j],
                multiple=active.sum(1) > 1,
                align_ring=best == name,
                tight=(best == j) & (angle[q, j] <= 4) & (error[q, j] <= 32),
            )

    run(x, "near", bullet[:, :3], bullet[:, 3], bullet[:, 4])
    run(x, "left", bullet[:, :3], bullet[:, 3], bullet[:, 4] - 15)
    run(x, "right", bullet[:, :3], bullet[:, 3], bullet[:, 4] + 15)
    run(z["pose"][:, 1], "end", bullet[:, :3], bullet[:, 3], bullet[:, 4])
    run(x, "head", pre, actor[:, 4], actor[:, 3])


def annotate(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 4] == 1) & (ev[:, 2] >= 0)]
    names = [
        "shot_before",
        "hit_before",
        "prior_named",
        "prior_from",
        "hurt_before",
        "same",
        "wrong",
        "ring_hit",
        "already",
        "after",
        "incoming",
        "answer",
        "threat",
        "post_other",
        "alive_seen",
    ]
    out = np.zeros((len(z["r"]), len(names)), bool)
    shot = z["view"] + z["fire"]
    for q in np.flatnonzero(z["fire"] < 999):
        r = z["r"][q]
        lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
        _, t, a, b, _, kind, hp = ev[lo:hi].T
        i, j = z["i"][q], z["j"][q]
        at = t - shot[q]
        firing = (kind == 2) & (a == i)
        assert (firing & (at == 0)).any()
        damage = (kind == 0) & (hp > 0) & (b >= 0) & (a // 5 != b // 5)
        inflict = damage & (a == i)
        hurt = damage & (b == i)
        before = (t >= z["view"][q] - 32) & (t < z["view"][q])
        current = at == 0
        between = (t >= z["view"][q]) & (at < 0)
        follow = (at > 0) & (at <= 32)
        out[q] = [
            np.any(mask)
            for mask in (
                firing & before,
                inflict & before,
                inflict & before & (b == j),
                hurt & before & (a == j),
                hurt & before,
                inflict & current & (b == j),
                inflict & current & (b != j),
                inflict & current & (b == z["ring"][q]),
                inflict & between & (b == j),
                inflict & follow & (b == j),
                hurt & current,
                hurt & follow & (a == j),
                hurt & between,
                inflict & follow & (b != j),
                firing & ((t >= z["view"][q]) & (t < shot[q])),
            )
        ]
    z.update(dict(zip(names, out.T, strict=True)))
    assert not z["alive_seen"].any()
    np.testing.assert_array_equal(z["threat"], (z["turn"] == 1) & (z["fire"] < 999))


def audit(z, d, rows):
    f = z["turn"] == 0
    fire = z["fire"] < 999
    m = f & z["away"]
    choice = z["selected"] & f
    assert choice.sum() == 439
    lead = z["lead"] + z["fire"]
    same = z["same"]
    wrong = z["wrong"] & ~same
    method = z["near"]
    err = z["named_angle"]
    named = z["ring"] == z["j"]
    proxy = z["near"] & ~wrong
    attack = same | proxy
    r = z["r"]
    shift = 0.5 * z["left"] + 0.5 * z["right"]
    order = np.lexsort((z["t"]["clock"][z["u"]], z["i"], z["view"] + z["fire"], r, ~m))
    first_shot = np.zeros(len(m), bool)
    _, ix = np.unique(np.c_[r, z["view"] + z["fire"], z["i"]][order], axis=0, return_index=True)
    first_shot[order[ix]] = True
    control = f & ~z["away"]

    def report(scope, k):
        if not k.any():
            return
        score = method[k].astype(float) - shift[k]
        row = dict(
            task="audit",
            scope=scope,
            n=k.sum(),
            available=z["covered"][k].sum(),
            alive=z["alive"][k].sum(),
            ring_matches=named[k].sum(),
            near=method[k].sum(),
            rate=method[k].mean(),
            raw=z["raw"][k].sum(),
            multiple=z["multiple"][k].sum(),
            tight=z["tight"][k].sum(),
            other=z["rival"][k].sum(),
            yaw=shift[k].mean(),
            pre=z["head"][k].sum(),
            end=z["end"][k].sum(),
            ring=z["align_ring"][k].sum(),
            same=same[k].sum(),
            different=wrong[k].sum(),
            both=(same & z["wrong"] & k).sum(),
            name_after=z["after"][k].sum(),
            name_half=((same | z["after"]) & k).sum(),
            other_after=z["post_other"][k].sum(),
            ring_hp=z["ring_hit"][k].sum(),
            earlier_fire=z["shot_before"][k].sum(),
            earlier_hit=z["hit_before"][k].sum(),
            earlier_named=z["prior_named"][k].sum(),
            earlier_from=z["prior_from"][k].sum(),
            same_hurt=z["incoming"][k].sum(),
            reply=z["answer"][k].sum(),
            evidence=attack[k].sum(),
            between=z["already"][k].sum(),
            ready_unique=(method[k] & ~z["multiple"][k]).sum(),
            ring_named=(z["align_ring"][k] & named[k]).sum(),
            median_angle=np.median(err[k]),
            lead=np.median(lead[k]) / 64,
            lag=np.median(z["fire"][k]) / 64,
            **stats(d.iloc[r[k]], score),
        )
        rows.append(row)
        if scope in ("all", "outside", "calls", "hp_named", "hp_other", "no_hp", "no_hp_aligned", "no_hp_off"):
            print(
                scope,
                k.sum(),
                "near",
                row["near"],
                "ring",
                row["ring"],
                "hp",
                row["same"],
                "other",
                row["different"],
                "follow",
                row["name_after"],
                "prior",
                row["earlier_fire"],
                flush=True,
            )

    no = ~(same | wrong)
    for name, k in {
        "all": f,
        "outside": m,
        "original": control,
        "outside_unique": m & first_shot,
        "hurt_first": fire & ~f & z["away"],
        "actor_only": m & (z["side"] == 0),
        "enemy_only": m & (z["side"] == 1),
        "mutual": m & (z["side"] == 2),
        "one_second": m & (lead >= 64),
        "instant": m & (z["fire"] == 0),
        "delayed": m & (z["fire"] >= 8),
        "tie": m & z["incoming"],
        "quiet": m & ~z["shot_before"],
        "firing_before": m & z["shot_before"],
        "fresh": m & ~z["shot_before"] & ~z["hurt_before"] & (z["fire"] >= 8),
        "clean_aligned": m & no & method & z["alive"] & z["covered"],
        "clean_off": m & no & ~method & z["alive"] & z["covered"],
        "hp_named": m & same,
        "hp_other": m & wrong,
        "no_hp": m & no,
        "no_hp_aligned": m & no & method,
        "no_hp_off": m & no & ~method,
        "calls": choice,
        "calls_name": choice & named,
        "calls_mismatch": choice & ~named,
        "calls_incoming": choice & z["incoming"],
        "calls_fresh": choice & ~z["shot_before"] & ~z["hurt_before"] & (z["fire"] >= 8),
        "calls_new": choice & ~z["shot_before"] & (z["fire"] >= 8),
        "calls_instant": choice & (z["fire"] == 0),
        "calls_unique": choice & ~z["multiple"],
        "calls_one": choice & (lead >= 64),
        "calls_no_line": choice & (z["side"] == 1),
        "calls_quiet": choice & ~z["shot_before"],
        "calls_wrong": choice & wrong,
    }.items():
        report(name, k)
    all_shots, records, impacts = z["counts"]
    rows.append(
        dict(
            task="coverage",
            n=len(fire),
            available=z["covered"].sum(),
            shots=fire.sum(),
            discharges=all_shots,
            records=records,
            impacts=impacts,
            origin=np.nanmedian(z["origin_error"]),
        )
    )
    rows.append(
        dict(
            task="deck",
            scope="all",
            n=z["ncall"],
            forecast=z["call_score"],
            contact=z["selected"].sum(),
            fire=choice.sum(),
            near=(choice & method).sum(),
            ring=(choice & z["align_ring"]).sum(),
            same=(choice & same).sum(),
            ring_hp=(choice & z["ring_hit"]).sum(),
            one_second=(choice & method & (lead >= 64)).sum(),
            ring_one=(choice & z["align_ring"] & (lead >= 64)).sum(),
        )
    )
    for tag, k in [
        ("matches", choice & named & same & method & (lead >= 64)),
        ("other_hit", choice & wrong & z["rival"]),
        ("different", choice & ~named & same & method),
        ("off", choice & ~method & no),
    ]:
        for q in np.flatnonzero(k)[np.argsort(-z["score"][k])[:2]]:
            print(
                "example",
                tag,
                r[q],
                z["t"]["clock"][z["u"][q]],
                z["i"][q],
                z["j"][q],
                z["ring"][q],
                z["lead"][q],
                z["fire"][q],
                round(z["score"][q], 4),
                round(err[q], 3),
                z["best"][q],
                z["side"][q],
                z["shot_before"][q],
                flush=True,
            )


def follow(z, d, rows):
    # Shift landmark to the end of the first discharge. Outcomes are
    # held out entirely. Controls use only the earlier sample and prior
    # poses, the shot and HP events through its tick.
    x = z["pose"][:, 0]
    i, j = z["i"], z["j"]
    q = np.arange(len(i))
    p = x[q, i]
    a = x[q, j]
    dist = np.linalg.norm(p[:, :3] - a[:, :3], axis=1)
    use = z["away"] & (z["turn"] == 0) & z["covered"] & z["alive"] & z["live_self"] & ~z["same"] & ~z["wrong"]
    y = z["after"]
    common = np.c_[
        z["side"] == 0,
        z["side"] == 2,
        z["fire"],
        z["lead"],
        z["incoming"],
        z["shot_before"],
        z["prior_named"],
        z["prior_from"],
        z["hurt_before"],
        dist,
        np.exp(-dist / 700),
        p[:, 5],
        a[:, 5],
        p[:, 6],
        a[:, 6],
        z["head"],
        np.nan_to_num(z["bullet"][:, [6, 7, 8]]),
    ]
    prior = np.c_[common, z["pre_focus"], z["pre_near"]]
    models = {
        "pose": prior,
        "actual": np.c_[
            prior,
            z["near"],
            z["tight"],
            z["rival"],
            z["raw"],
            np.exp(-z["named_angle"] / 4),
            np.exp(-z["named_error"] / 40),
        ],
        "rotated": np.c_[prior, z["left"], z["right"]],
    }
    with np.load(OUT / "islegrid-local.npz") as f:
        lookup = np.searchsorted(f["r"], z["r"])
        np.testing.assert_array_equal(f["r"][lookup], z["r"])
        for split in ("strict", "maps", "teams", "extra"):
            train = f[split + "_train"][:, lookup] & use
            held = f[split + "_test"][:, lookup] & use
            assert not (train & held).any() and held.sum(0).max() == 1
            test = held.any(0)
            preds = {}
            for tag, mat in models.items():
                p = np.zeros(len(y))
                assert np.isfinite(mat).all()
                for tr, te in zip(train, held, strict=True):
                    if te.any():
                        p[te] = odds(mat.astype(float), tr, te, y)
                preds[tag] = p
            for tag in ("pose", "rotated"):
                a = (preds[tag][test] - y[test]) ** 2
                b = (preds["actual"][test] - y[test]) ** 2
                rows.append(
                    dict(
                        task="follow",
                        scope=split,
                        ref=tag,
                        n=test.sum(),
                        events=y[test].sum(),
                        rate=y[test].mean(),
                        forecast=preds["actual"][test].mean(),
                        base=a.mean(),
                        score=b.mean(),
                        gain=(a - b).mean(),
                        **stats(d.iloc[z["r"][test]], a - b),
                    )
                )
                print(
                    split,
                    tag,
                    len(a),
                    round(a.mean(), 6),
                    round(b.mean(), 6),
                    round(rows[-1]["series_low"], 6),
                    flush=True,
                )


def evaluate(d, z):
    rows = []
    load(z)
    deck(z)
    annotate(z)
    alignment(z)
    audit(z, d, rows)
    follow(z, d, rows)
    pd.DataFrame(rows).to_csv(OUT / "yarrowbaycue.csv", index=False, float_format="%.10f")


def main():
    d = development()[0]
    z = build()
    if len(sys.argv) > 1:
        cache(d, z, *map(int, sys.argv[1:]))
        return
    evaluate(d, z)


if __name__ == "__main__":
    main()
