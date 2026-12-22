"""Riebeckite. Which active items drive Flank's ammo term?

Development only at Crocidolite's +2 second pauses. Reconstruct Pair
with the existing held CPU inputs, Goethite's static grid and the
Braunite bridge. Verify against prior Relay and Flank Brier scores on
all three splits. Strict excludes event, teams and map in the original
fits. Teams permits the map. Maps excludes that map. First keeps one
earliest eligible pause per round for each subset. Equal gives each
round unit total weight. Series intervals resample whole series at
fixed predictions. Extensive screening and overlapping readings make
these descriptive intervals. The uncertainty from fitting and model
selection is omitted. No held validation or confirmation labels.

Read active item names directly at five frames from each development
demo. Check health and ammo for all ten slots and retain no player
account IDs. The optional recomputable item cache lives in user tmpfs.
Use the last 16-tick pose strictly before the injury as Pre, one
quarter earlier as Previous, the next pose as Origin and one more
quarter later as Post. Post is 16 to 31 ticks after injury. Late
is the actual pause. All poses through the pause only. Weapon name
changes can miss a switch within one interval or a pickup of the same
type. Ammo is the active item's field, zero-filled if missing.

Flank credits the surviving victim when Pre yaw cosine toward the
source exceeds .7 and Post ammo is below three. Scale by .9 times
the Hausmannite site weight. Pressure removes just this term, holding
Flank's rear and pivot adjustments fixed. Wrong substitutes a living
teammate's ammo when possible. Keep variants limit this term to the
named cases. Replace uses the chosen indicator instead of low ammo.
Add and Less adjust the credit by half the original scale, Flat
uses .1 log odds without site and yaw. Signed sum T minus CT.
Stance adds .12 for Post knife or sniper, -.12 for utility or C4,
.08 for Recent and .4 times the original frontal site weight for
reload. Weights and terms chosen after seeing development scores.
Stance_wrong keeps Flank and substitutes a living ally for additions.
Decompose averages each group's Brier contribution when its term
is added first and last relative to the complement. Every group
and its Rest sum to the exact gain from Pressure to Flank.

Item shares use face-on, low-ammo readings. Unique keeps one first
reading per round, victim and injury tick. Round keeps one first low
reading per round. Front ignores ammo. Comparison requires a firearm
with at least three rounds. Fresh excludes multiple sources and hits
in the prior 32 ticks. Repeat has such a prior hit. Gun requires a
selected firearm, Other a knife, explosive or utility. Switched compares
Pre to Post. Transition also checks Origin. Held requires all three
names to agree. Same is Held with a firearm. Recent extends Transition
to include Previous. Used requires a stable firearm with a positive
number of observed shots since Pre through Post exactly matching the
ammo drop. Fired is an observed shot in ticks +1 through +16,
Pre_fired in -16 through -1. Returning and Revenge are damage and
kill by the victim against the source after injury through Post.
A shot need not target the source. Site, aim and item readings are
spectator proxies and establish neither perception nor causality.

Shift counts the first threshold crossing in each round, oriented
toward the gaining side. Next kill is the unique opposing gun kill
within two seconds with a possible return within 1.5 seconds. Lead
is median seconds to that kill if present. Round outcomes and these
later events are scoring targets only.
"""

import time
from pathlib import Path

import crocidolitevalue16 as c
import numpy as np
import pandas as pd
from braunitebridge16 import histories, roster
from estuarygun16 import DemoParser, sources
from goethitefield16 import grid

FILE = c.OUT / "riebeckitevalue.csv"
CACHE = Path("/run/user/1000/ch16-riebeckite-items.npz")


def poses(z, d):
    r, v, dt = d["r"], d["v"], d["dt"]
    h = dt // 16
    lag = 16 * np.stack([h * 0, h + 2, h + 1, h, h - 1], 1)
    x = c.frames(z, r, lag)[:, [1, 2, 3, 4, 0]]
    ticks = z["tick"][r, None] - lag[:, [1, 2, 3, 4, 0]]
    assert (ticks <= z["tick"][r, None]).all()
    np.testing.assert_array_equal(x[np.arange(len(r)), 3, v, 8], d["mag"])
    return x, ticks


def names(z, d, frame, x, ticks):
    r = d["r"]
    keys = dict(ticks=ticks, rounds=z["r"][r], victim=d["v"])
    if CACHE.exists():
        with np.load(CACHE) as f:
            for k, w in keys.items():
                np.testing.assert_array_equal(w, f[k])
            np.testing.assert_array_equal(f["hp"], x[:, :, :, 5])
            np.testing.assert_array_equal(f["ammo"], x[:, :, :, 8])
            return f["words"][f["items"]]
    begin = time.monotonic()
    with np.load(c.OUT / "refugegrid-local.npz") as f:
        starts = f["start"][z["ix"][r]]
    names = (frame.series.astype(str) + "/" + frame.demo).to_numpy()[r]
    groups = pd.Series(names).groupby(names).indices
    lookup = {k: p for p, k in sources() if k in groups}
    assert len(groups) == len(lookup) == 83
    items = np.empty(x.shape[:3], "U48")
    for i, (k, idx) in enumerate(groups.items(), 1):
        start = starts[idx]
        t = ticks[idx]
        parser = DemoParser(str(lookup[k]))
        tab = parser.parse_ticks(
            ["team_num", "health", "active_weapon_name", "active_weapon_ammo"],
            ticks=np.unique(np.r_[start, t.ravel()]).tolist(),
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for s in np.unique(start):
            fi = tab.loc[s]
            order = [j for team in (2, 3) for j in sorted(fi.index[(fi.team_num == team) & (fi.health > 0)])]
            assert len(order) == 10
            ids = idx[start == s]
            state = tab.reindex(pd.MultiIndex.from_product([ticks[ids].ravel(), order]))
            for key, j in [("health", 5), ("active_weapon_ammo", 8)]:
                np.testing.assert_array_equal(state[key].fillna(0).to_numpy().reshape(-1, 5, 10), x[ids, :, :, j])
            items[ids] = state.active_weapon_name.fillna("").str.lower().to_numpy().reshape(-1, 5, 10)
        print(i, k, round(time.monotonic() - begin, 2), flush=True)
    code, words = pd.factorize(items.ravel(), sort=True)
    print(words)
    np.savez(
        CACHE,
        **keys,
        hp=x[:, :, :, 5].astype("i2"),
        ammo=x[:, :, :, 8].astype("i2"),
        items=code.reshape(items.shape).astype("i2"),
        words=np.asarray(words, dtype=str),
    )
    return items


def extract():
    z = c.sample()
    frame = c.development()[0].iloc[z["r"]].reset_index(drop=True)
    entries = c.events(z)[3]
    _, d, _, _ = c.retreat(z, entries)
    x, ticks = poses(z, d)
    names(z, d, frame, x, ticks)


def classes(items):
    # Parse the selected slot rather than the inventory. Use exact demo spellings.
    names, ids = np.unique(items, return_inverse=True)
    codes = np.zeros(len(names), int)
    for i, k in enumerate(names):
        if not k:
            continue
        if any(w in k for w in ("knife", "karambit", "bayonet", "daggers", "kukri", "navaja", "stiletto", "talon")):
            codes[i] = 1
        elif any(w in k for w in ("grenade", "flashbang", "molotov", "decoy")):
            codes[i] = 2
        elif "explosive" in k or "c4" in k:
            codes[i] = 3
        elif k in ("awp", "ssg 08", "scar-20", "g3sg1"):
            codes[i] = 4
        elif k in ("ak-47", "m4a1-s", "m4a4", "famas", "galil ar", "aug", "sg 553"):
            codes[i] = 5
        elif k in (
            "cz75-auto",
            "desert eagle",
            "dual berettas",
            "five-seven",
            "glock-18",
            "p2000",
            "p250",
            "tec-9",
            "usp-s",
            "r8 revolver",
        ):
            codes[i] = 6
        elif k == "zeus x27":
            codes[i] = 8
        else:
            assert k in ("mac-10", "mag-7", "mp7", "mp9", "nova", "xm1014")
            codes[i] = 7
    print("items", dict((j, list(names[codes == j].tolist())) for j in range(9)))
    return codes[ids].reshape(items.shape)


def features(z, frame, d, groups):
    x, ticks = poses(z, d)
    items = names(z, d, frame, x, ticks)
    family = classes(items)
    r, v, j, dt = d["r"], d["v"], d["j"], d["dt"]
    n = len(r)
    a = np.arange(n)
    q = z["tick"][r] - dt
    assert ((ticks[:, 1] < q) & (q <= ticks[:, 2]) & (ticks[:, 3] <= z["tick"][r])).all()
    peer = c.rotate(z["live"][r])[a, v]
    with np.load(c.OUT / "popfire-local.npz") as f:
        row, e = c.window(f["events"], z["r"][r], q - 65, 96)
    take = e[:, 1] <= ticks[row, 3]
    row, e = row[take], e[take]
    assert (e[:, 1] <= z["tick"][r[row]]).all()
    age = e[:, 1] - q[row]
    valid = (e[:, 1] <= ticks[row, 3]) & (e[:, 2] >= 0) & (e[:, 4] == 1)
    shot = valid & (e[:, 5] == 2)
    hit = valid & (e[:, 5] == 0) & (e[:, 6] > 0) & (e[:, 3] == j[row])
    kill = valid & (e[:, 5] == 1) & (e[:, 3] == j[row])

    def counts(mask, actor=v):
        flag = mask & (e[:, 2] == actor[row])
        return np.bincount(row[flag], minlength=n)

    pre = counts(shot & (age >= -16) & (age < 0))
    prior = counts(shot & (age >= -32) & (age < -16))
    post = counts(shot & (age > 0) & (age <= 16))
    later = counts(shot & (age > 16))
    burst = counts(shot & (e[:, 1] > ticks[row, 1]))
    counter = counts(hit & (age > 0))
    before = counts(hit & (age <= 0))
    won = counts(kill & (age > 0))
    target = items[a, :, v]
    mag = x[a, :, v, 8]
    cat = family[a, 3, v]
    pre_cat = family[a, 1, v]
    gun = (cat >= 4) & (cat <= 7)
    non = (cat >= 1) & (cat <= 3)
    low = d["front"] & (d["mag"] < 3)
    assert np.array_equal(low & (d["near"] > 0), d["short"] > 0)
    switched = target[:, 1] != target[:, 3]
    through = (target[:, 1] != target[:, 2]) | (target[:, 2] != target[:, 3])
    past = target[:, 0] != target[:, 1]
    since = target[:, 3] != target[:, 4]
    stable = ~through
    full = (mag[:, 3] >= 3) & gun
    empty = mag[:, 3] == 0
    spent = stable & gun & (burst > 0) & (mag[:, 1] - mag[:, 3] == burst)
    reload = x[a, 3, v, 9] > 0
    reached = low & (mag[:, 1] >= 3)
    fired = post > 0
    flags = dict(
        low=low,
        empty=empty,
        gun=gun,
        other=non,
        unknown=cat == 0,
        zeus=cat == 8,
        knife=cat == 1,
        grenade=cat == 2,
        bomb=cat == 3,
        sniper=cat == 4,
        rifle=cat == 5,
        pistol=cat == 6,
        remaining=cat == 7,
        empty_gun=gun & empty,
        low_gun=gun & ~empty,
        switched=switched,
        transition=through,
        recent=through | past,
        held=stable,
        same=stable & gun,
        kept=stable & gun & ~past,
        changed=switched & gun,
        used=spent,
        lowered=reached,
        earlier=past,
        later=since,
        pre_fired=pre > 0,
        prior=prior > 0,
        fired=fired,
        later_fired=later > 0,
        blocked=reload,
        returning=counter > 0,
        damaged=before > 0,
        revenge=won > 0,
        lost=~z["live"][r, j],
        reload_held=reload & stable,
        into_gun=switched & gun & (pre_cat < 4),
        out_gun=switched & non & (pre_cat >= 4) & (pre_cat <= 7),
        to_gun=switched & gun & (pre_cat >= 4) & (pre_cat <= 7),
        empty_after=spent & empty,
        active=burst > 0,
        started=target[:, 1] != target[:, 2],
        finished=target[:, 2] != target[:, 3],
        fired_switch=switched & fired,
        won_switch=switched & (won > 0),
        fired_gun=fired & gun,
        quiet_gun=~fired & gun,
        knife_switch=switched & (cat == 1),
        grenade_switch=switched & (cat == 2),
        same_other=stable & non,
        held_knife=stable & (cat == 1),
        held_grenade=stable & (cat == 2),
        surviving=z["live"][r, j],
        new_shot=fired & (pre == 0),
        continuing=fired & (pre > 0),
        armed_switch=(pre_cat >= 4) & (pre_cat <= 7) & switched,
        gone_switch=switched & ~z["live"][r, j],
    )
    masks = {
        "all": low,
        "unique": low & groups["unique"],
        "fresh": low & groups["fresh"],
        "repeat": low & groups["repeat"],
        "single": low & groups["isolate"],
        "zero": low & groups["unique"] & empty,
        "one_two": low & groups["unique"] & ~empty,
        "weapon": low & groups["unique"] & gun,
        "not_weapon": low & groups["unique"] & non,
        "comparison": d["front"] & full & groups["unique"],
        "front": d["front"] & groups["unique"],
        "anchor": low & groups["trigger"],
        "same_name": low & groups["unique"] & stable,
        "changed": low & groups["unique"] & switched,
        "to_knife": low & groups["unique"] & switched & (cat == 1),
        "to_grenade": low & groups["unique"] & switched & (cat == 2),
        "stayed_gun": low & groups["unique"] & stable & gun,
        "remaining": low & groups["unique"] & z["live"][r, j],
    }
    order = np.flatnonzero(low)
    mask = np.zeros(n, bool)
    mask[order[np.unique(z["r"][r[order]], return_index=True)[1]]] = True
    masks["round"] = mask
    for tag, idx in masks.items():
        print(tag, int(idx.sum()), {k: int(h[idx].sum()) for k, h in flags.items() if h[idx].any()})
    print(pd.crosstab(target[low, 3], mag[low, 3]))
    print(pd.crosstab(target[low & switched, 1], target[low & switched, 3]))
    return dict(
        flags=flags,
        masks=masks,
        cat=cat,
        mag=mag,
        before=before,
        counter=counter,
        pre=pre,
        post=post,
        burst=burst,
        peer=peer,
        items=target,
        family=family,
        shots=later,
        wrong_mag=x[a, 3, peer, 8],
        wrong_post=counts(shot & (age > 0) & (age <= 16), peer),
        wrong_switch=items[a, 1, peer] != items[a, 3, peer],
        wrong_cat=family[a, 3, peer],
        wrong_recent=(items[a, :3, peer] != items[a, 3, peer][:, None]).any(1),
        wrong_reload=x[a, 3, peer, 9] > 0,
        prior=prior,
        ticks=ticks,
    )


def background():
    z = c.sample()
    frame = c.development()[0].iloc[z["r"]].reset_index(drop=True)
    relay, _, _, entries = c.events(z)
    bank, d, groups, _ = c.retreat(z, entries)
    f = features(z, frame, d, groups)
    return z, frame, bank, d, groups, f, relay


def bases(z, frame, relay):
    start = time.monotonic()
    idx, _ = c.labels(z)
    order = roster()
    focus, _, _, p = c.reserves(z)
    angle = grid(z, frame, p)[1]["pair"]
    old, _, trace, missing = c.build(z)
    mesh = c.bank(z, frame)
    details = c.lanes(z, mesh)
    opts, _ = c.signals(z, mesh, details)
    reset, _, data, _ = c.moments(z, trace, missing)
    prev, _, details = c.courses(z, data)
    brace, _ = c.moves(z, frame, data, details)
    out = {}
    for s in ("strict", "teams", "maps"):
        _, half, dmg, res = histories(z, frame, s, idx, order)
        full = c.perturb(c.perturb(half, 0.5 * (dmg + res)), focus["focus"].sum(1))
        prior = c.perturb(full, angle)
        for shift in [opts["guard"], old["split"], reset["reset"], prev["course"], brace["brace"], relay["relay"]]:
            prior = c.perturb(prior, shift)
        out[s] = prior
    np.testing.assert_allclose(np.mean((z["win"] - out["strict"]) ** 2), 0.1243907526, atol=1e-9, rtol=0)
    print("rebuilt", round(time.monotonic() - start, 2))
    return out


def updates(z, d, groups, f):
    h = f["flags"]
    r, j, v = d["r"], d["j"], d["v"]
    mag = f["mag"]
    n = len(z["r"])

    def pool(w):
        return np.bincount(r, weights=c.SIGN[v] * w, minlength=n)

    amount = 0.9 * d["front"] * d["near"]
    bonus = d["short"]
    result = dict(
        flank=pool(bonus),
        pressure=pool(bonus * 0),
        reverse=-pool(bonus),
        small=pool(0.5 * bonus),
        large=pool(1.5 * bonus),
    )
    for k, flag in h.items():
        result["keep_" + k] = pool(bonus * flag)
    for k, flag in dict(
        first=groups["unique"],
        fresh=groups["fresh"],
        anchor=groups["trigger"],
        wrong=f["wrong_mag"] < 3,
        recent=f["wrong_switch"],
        earlier=mag[:, 1] < 3,
        late=mag[:, 4] < 3,
        previous=mag[:, 0] < 3,
        origin=mag[:, 2] < 3,
    ).items():
        result[k] = pool(amount * flag if k not in ("first", "fresh", "anchor") else bonus * flag)
    for k, flag in dict(
        gun=h["gun"],
        switched=h["switched"],
        changed=h["recent"],
        fire=h["fired"],
        counter=h["returning"],
        grenade=h["grenade"],
        knife=h["knife"],
        pre=h["pre_fired"],
        lost=h["lost"],
        block=h["blocked"],
        burst=h["active"],
        spent=h["used"],
        still=h["held"],
        peer=f["wrong_post"] > 0,
    ).items():
        result["replace_" + k] = pool(amount * flag)
        result["add_" + k] = pool(bonus + amount * 0.5 * flag)
        result["less_" + k] = pool(bonus - amount * 0.5 * flag)
    for k, flag in dict(
        fired=h["fired"],
        before=h["pre_fired"],
        late=f["shots"] > 0,
        prior=f["prior"] > 0,
        burst=h["active"],
        switch=h["switched"],
        reload=h["blocked"],
        sniper=h["sniper"],
        rifle=h["rifle"],
        pistol=h["pistol"],
        depleted=h["used"],
        cool=h["recent"],
        hurt=h["returning"],
        knife=h["knife"],
        grenade=h["grenade"],
        bomb=h["bomb"],
        shooter_alive=z["live"][r, j],
        paused=h["lost"] & h["fired"],
    ).items():
        result["flat_" + k] = pool(bonus + flag * 0.1)
        result["flat_less_" + k] = pool(bonus - flag * 0.1)

    def stance(cat, change, reload):
        role = 0.12 * (((cat == 1) | (cat == 4)).astype(float) - ((cat == 2) | (cat == 3)))
        return role + 0.08 * change + 0.4 * amount * reload

    activity = stance(f["cat"], h["recent"], h["blocked"])
    result["stance"] = pool(bonus + activity)
    result["stance_half"] = pool(bonus + activity * 0.5)
    result["stance_bare"] = pool(activity)
    result["stance_wrong"] = pool(bonus + stance(f["wrong_cat"], f["wrong_recent"], f["wrong_reload"]))
    result["stance_unique"] = pool(bonus + activity * groups["unique"])
    result["stance_gun"] = pool(bonus + activity * h["gun"])
    result["stance_front"] = pool(bonus + activity * d["front"])
    result["stance_low"] = pool(bonus + activity * h["low"])
    for k in [1, 2, 4, 5, 6, 8, 10]:
        result["clip_" + str(k)] = pool(amount * (mag[:, 3] < k))
    return result


def diagnose(rows, z, frame, d, groups, f):
    r, v = d["r"], d["v"]
    for key, mask in f["masks"].items():
        if mask.sum() < 5:
            continue
        sub = frame.iloc[r[mask]]
        values = np.column_stack([flag[mask] for flag in f["flags"].values()])
        band = c.intervals(sub, np.ones(len(sub)), values)
        for k, flag in enumerate(f["flags"]):
            rows.append(
                dict(
                    split="items",
                    scope=key,
                    task="share",
                    model=flag,
                    n=len(sub),
                    score=values[:, k].mean(),
                    positive=int(values[:, k].sum()),
                    rounds=len(np.unique(z["r"][r[mask]])),
                    series_n=band["series_n"][k],
                    series_low=band["series_low"][k],
                    series_high=band["series_high"][k],
                )
            )
    for key in ["all", "unique", "zero", "one_two", "round"]:
        mask = f["masks"][key]
        names, count = np.unique(f["items"][mask, 3], return_counts=True)
        for name, ct in zip(names, count, strict=True):
            rows.append(
                dict(
                    split="items",
                    scope=key,
                    task="item",
                    model=name or "missing",
                    n=mask.sum(),
                    positive=ct,
                    score=ct / mask.sum(),
                )
            )
    # Evaluate the observed local gun response on pause-safe timings.
    for tag, flag in f["flags"].items():
        ix = f["masks"]["unique"] & flag
        if ix.sum() < 15:
            continue
        subset = frame.iloc[r[ix]]
        shot = (f["post"] > 0)[ix]
        win = z["win"][r[ix]] == (v[ix] < 5)
        values = np.stack([shot, win], 1)
        band = c.intervals(subset, np.ones(len(subset)), values)
        for i, name in enumerate(["shot16", "victory"]):
            rows.append(
                dict(
                    split="items",
                    scope=tag,
                    task=name,
                    model="low",
                    n=ix.sum(),
                    positive=int(values[:, i].sum()),
                    score=values[:, i].mean(),
                    series_n=band["series_n"][i],
                    series_low=band["series_low"][i],
                    series_high=band["series_high"][i],
                )
            )


def compare(rows, z, frame, d, groups, f, s, pred):
    y = z["win"]
    r = d["r"]
    h = f["flags"]
    low = f["masks"]["all"]

    def pause(flag):
        return np.bincount(r, weights=flag, minlength=len(y)) > 0

    tests = dict(
        low=low,
        firearm=low & h["gun"],
        nonfirearm=low & h["other"],
        zero=low & h["empty"],
        changed=low & h["switched"],
        stable=low & h["held"],
        switched=low & h["recent"],
        spent=low & h["used"],
        firearm_zero=low & h["empty_gun"],
        one_two=low & ~h["empty"],
        repeat=low & groups["repeat"],
        first_hit=low & groups["unique"],
        fresh=low & groups["fresh"],
        anchor=low & groups["trigger"],
        fired=low & h["fired"],
        held_firearm=low & h["same"],
        no_return=low & ~h["fired"],
        peer=low & (f["peer"] != d["v"]),
        post_won=low & h["revenge"],
    )
    names = [
        "pressure",
        "flank",
        "wrong",
        "earlier",
        "origin",
        "late",
        "keep_gun",
        "keep_other",
        "keep_switched",
        "keep_same",
        "keep_fired",
    ]
    for tag, flag in tests.items():
        mask = pause(flag)
        if mask.sum() < 15:
            continue
        c.assess(
            rows, dict(r=z["r"][mask]), frame.iloc[mask], s, tag, y[mask], {k: pred[k][mask] for k in names}, ["flank"]
        )
    if s != "strict":
        return
    for name in sorted(frame["map"].unique()):
        m = frame["map"].to_numpy() != name
        c.assess(
            rows,
            dict(r=z["r"][m]),
            frame.iloc[m],
            s,
            "omit_" + name,
            y[m],
            {k: pred[k][m] for k in ["flank", "pressure", "wrong"]},
            ["flank"],
        )


def examples(rows, z, frame, pred, d, f):
    prior = pred["pressure"]
    price = pred["flank"]
    r = d["r"]
    y = z["win"]
    h = f["flags"]

    def clocks(flag):
        return np.bincount(r, weights=flag, minlength=len(y))

    low = f["masks"]["all"]
    for tag, flag in dict(
        low=low,
        gun=low & h["gun"],
        stable=low & h["same"],
        switch=low & h["switched"],
        non=low & h["other"],
        returned=low & h["returning"],
        empty=low & h["empty_gun"],
        shot=low & h["fired"],
    ).items():
        for cut in (0.0, 0.025, 0.05):
            ids = np.flatnonzero((clocks(flag) > 0) & (abs(price - prior) > max(cut, 1e-7)))
            if not len(ids):
                continue
            ix = ids[np.unique(z["r"][ids], return_index=True)[1]]
            up = price[ix] > prior[ix]
            won = up == y[ix]
            old = np.where(up, prior[ix], 1 - prior[ix])
            new = np.where(up, price[ix], 1 - price[ix])
            lag = z["kill_lag"][ix]
            lead = lag <= 128
            rows.append(
                dict(
                    split="strict",
                    scope=tag,
                    task="shift",
                    model="flank",
                    ref="pressure",
                    cut=cut,
                    n=len(ix),
                    rounds=len(np.unique(z["r"])),
                    positive=int(won.sum()),
                    prior=old.mean(),
                    forecast=new.mean(),
                    observed=won.mean(),
                    next_kill=lead.sum(),
                    traded=z["trade"][ix].sum(),
                    lead_median=np.median(lag[lead]) / 64 if lead.any() else None,
                    gain=((old - won) ** 2 - (new - won) ** 2).mean(),
                )
            )
            if cut != 0.0:
                continue
            for good in (True, False):
                subset = ix[(won == good) & (clocks(low)[ix] == 1)]
                if not len(subset):
                    continue
                p = subset[np.argmax(abs(price[subset] - prior[subset]))]
                i = np.flatnonzero((r == p) & flag)[0]
                a = frame.iloc[p]
                print(
                    "case",
                    tag,
                    good,
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][p],
                    "wound",
                    z["tick"][p] - d["dt"][i],
                    "source",
                    d["j"][i],
                    "victim",
                    d["v"][i],
                    "pressure",
                    round(prior[p], 4),
                    "flank",
                    round(price[p], 4),
                    "T",
                    int(y[p]),
                    "ticks",
                    f["ticks"][i],
                    "items",
                    f["items"][i].tolist(),
                    "ammo",
                    f["mag"][i],
                    "shot",
                    f["pre"][i],
                    f["post"][i],
                    "return",
                    f["counter"][i],
                    "next",
                    z["src"][p],
                    z["dst"][p],
                    z["kill_lag"][p],
                    z["trade"][p],
                )


def decompose(rows, z, frame, d, f, pred, s):
    y = z["win"]
    flags = f["flags"]
    low = flags["low"]
    ammo = d["short"]
    r = d["r"]
    v = d["v"]
    # With fixed pressure, split the ammo shift into two additive groups in
    # log odds. Average the Brier improvement from applying either group
    # first and last. Contributions sum exactly for every forecast.
    masks = dict(
        gun=flags["gun"],
        empty=flags["empty"],
        switch=flags["switched"],
        transition=flags["transition"],
        held_gun=flags["same"],
        gun_change=flags["changed"],
        other=flags["other"],
        spent=flags["used"],
        shot=flags["fired"],
        returned=flags["returning"],
        reload=flags["blocked"],
        won=flags["revenge"],
        out_gun=flags["out_gun"],
        lost=flags["lost"],
        gun_exhausted=flags["empty_gun"],
        recent=flags["recent"],
        earlier=flags["earlier"],
        later=flags["later"],
        gun_left=flags["low_gun"],
        grenade_switch=flags["grenade_switch"],
        knife_switch=flags["knife_switch"],
        still_other=flags["same_other"],
        stable_grenade=flags["held_grenade"],
        gun_shot=flags["fired_gun"],
        non_shot=flags["quiet_gun"],
        switch_win=flags["won_switch"],
        no_switch_gun=flags["kept"],
        moving=(d["end"] > 0.1),
        multiple=f["burst"] >= 2,
    )

    def gain(w):
        return np.bincount(r, weights=w * ammo * c.SIGN[v], minlength=len(y))

    def error(p):
        return (p - y) ** 2

    blank = pred["pressure"]
    full = pred["flank"]
    total = error(blank) - error(full)
    bank = {}
    for name, mask in masks.items():
        partial = c.perturb(blank, gain(mask))
        inverse = c.perturb(blank, gain(~mask))
        bank[name] = 0.5 * (total + error(inverse) - error(partial))
        bank["rest_" + name] = total - bank[name]
    for scope, idx in [("all", np.arange(len(y))), ("first", np.unique(z["r"], return_index=True)[1])]:
        val = np.column_stack(list(bank.values()))[idx]
        conf = c.intervals(frame.iloc[idx], np.ones(len(idx)), val)
        for i, key in enumerate(bank):
            m = masks[key.removeprefix("rest_")]
            if key.startswith("rest_"):
                m = ~m
            emit = low & m & np.isin(r, idx)
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task="decompose",
                    model=key,
                    n=len(idx),
                    positive=int(emit.sum()),
                    rounds=len(np.unique(z["r"][r[emit]])),
                    gain=val[:, i].mean(),
                    base=total[idx].mean(),
                    **{k: a[i] for k, a in conf.items()},
                )
            )


def main():
    z, frame, bank, d, groups, f, relay = background()
    output = []
    diagnose(output, z, frame, d, groups, f)
    vals = updates(z, d, groups, f)
    np.testing.assert_allclose(vals["flank"], bank["only_ammo"], atol=1e-9)
    bases_by_split = bases(z, frame, relay)
    baseline = pd.read_csv(c.FILE)
    y = z["win"]
    for s, base in bases_by_split.items():
        pred = {k: c.perturb(base, bank["only_pressure"] + delta) for k, delta in vals.items()}
        pred["relay"] = base
        reference = baseline.query("split == @s & task == 'win' & scope == 'all' & ref == 'relay'").iloc[0]
        for k, score in [("flank", reference.score), ("relay", reference.base)]:
            np.testing.assert_allclose(np.mean((y - pred[k]) ** 2), score, atol=1e-9, rtol=0)
        if s == "strict":
            print("rank", sorted((round(np.mean((p - y) ** 2), 8), k) for k, p in pred.items()))
        c.assess(output, z, frame, s, "win", y, pred, ["flank"])
        c.equal(output, z, frame, s, pred, "flank")
        control = {
            k: pred[k]
            for k in (
                "flank",
                "pressure",
                "stance",
                "stance_half",
                "stance_bare",
                "stance_wrong",
                "stance_unique",
                "stance_gun",
                "stance_front",
                "stance_low",
            )
        }
        c.assess(output, z, frame, s, "screen", y, control, ["stance"])
        c.equal(output, z, frame, s, control, "stance")
        compare(output, z, frame, d, groups, f, s, pred)
        decompose(output, z, frame, d, f, pred, s)
        if s == "strict":
            examples(output, z, frame, pred, d, f)
    pd.DataFrame(output).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
