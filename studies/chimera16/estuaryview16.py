"""Development-only observer forecasts after anonymous step estimates.
Run with --pull for per-demo weapon telemetry after deltaview16 --pull.
Then run without arguments. Use inletview16 quiet preplant step cohort and
a forecast 32 ticks later, conditioned on no intervening own shots, HP
loss or round end. Predict through 96 more ticks or round end. No future
features or unseen enemy positions. Team telemetry assumed. Steps cannot
prove hearing or the reason for switching weapons.

Baseline is deltaview16 detail for contact and clip for conditional
direction. Joint sums squared errors for no strict firearm exchange,
outgoing first or incoming first. Net subtracts incoming from outgoing.
Ties count as neither. Direction is fit only among training contacts.
Direct fits net directly. Each refit excludes test teams, tournament
and map. Loss gains are positive for lower squared errors, with pointwise
95% series resampling intervals holding predictions fixed. Exploratory.

Use active-name changes at 8 Hz, which can miss brief switches. Hold or
acquire means a change ending in a loaded firearm without reload. Lag is
the age of the first sampled frame of the final equip, capped at 32 ticks.
Wait estimates the larger of the available primary and deployment timers
on loaded firearms per reticleraw16, capped at 128 ticks, zero elsewhere.
A missing deployment timer uses primary alone. Peer uses next living ally,
with self fallback. Old uses previous half second. React includes timer,
switch and products with changed positive flash report or recent frontal
opening. These reports cannot establish blindness. Family is active gun
group. Economy combines own and friendly equipment value at freeze end
and pause with friendly roster, HP and armor at pause. Funded adds family.
One_round retains earliest eligible observation, breaking ties by row.

Wait correction moves a fraction wait/96 (up to 1) of outgoing-first mass
to neither, approximating uniform times. Short masks near-term gunfire
predictions exceeding the available time by over one tick. Compare
single timers (zero delay on missing timer), and a fixed switch delay
of 64 ticks minus observed age applied only after a sampled switch
ending loaded. Mask rows give the sample size suppressed by each rule,
including any shots within horizon, and unadjusted mean. Short scores
and alerts report observed rate and predicted mean. Alert chooses first
>=25% contact forecast per observer-round. Early_hit means outgoing first
under 32 ticks in audits and either direction under 32 ticks for alerts.
Gain in audit and alert rows means mean net. Too_soon counts firearm shots
earlier than untruncated timer minus a tick within the 96-tick horizon.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from bayview16 import fit
from coveview16 import identities
from deltaview16 import ROOT as OLD
from deltaview16 import assemble, flash, inventory
from fireclock16 import DemoParser, sources
from gapfresh16 import rotate
from history16 import OUT, development
from inletview16 import prepare
from reticleraw16 import FIELDS
from rotateroute16 import bootstrap

ROOT = OUT / "estuaryview_local"
COLUMNS = FIELDS[:5] + ["active_weapon_ammo", "is_in_reload", "health"]
OFFSETS = np.arange(-32, 33, 8)


def scan(job):
    path, name, rows, ix = job
    file = ROOT / (name + ".npz")
    if file.exists():
        with np.load(file) as z:
            np.testing.assert_array_equal(z["r"], ix)
        return len(ix)
    bounds = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
    start, stop = bounds[rows[:, 0] - 1].T
    ticks = start[:, None] + rows[:, 1, None] * 64 + OFFSETS
    assert (ticks >= start[:, None]).all() and (ticks <= stop[:, None]).all()
    demo = DemoParser(str(path))
    raw = demo.parse_ticks(
        ["active_weapon_name", "team_num", *COLUMNS], ticks=np.unique(np.r_[start, ticks.ravel()]).tolist()
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    raw["code"], items = pd.factorize(raw.active_weapon_name.fillna(""), sort=True)
    x = np.zeros((len(ix), len(OFFSETS), 10, len(COLUMNS) + 1), "f")
    for s in np.unique(start):
        f = raw.loc[s]
        ids = [k for team in (2, 3) for k in sorted(f.index[(f.team_num == team) & (f.health > 0)])]
        assert len(ids) == 10
        take = start == s
        entry = raw.reindex(pd.MultiIndex.from_product([ticks[take].ravel(), ids]))
        x[take] = (
            entry[COLUMNS + ["code"]]
            .to_numpy(dtype=np.float32, na_value=np.nan)
            .reshape(-1, len(OFFSETS), 10, x.shape[-1])
        )
    old = np.load(OLD / (name + ".npz"))["x"]
    np.testing.assert_array_equal(old[..., 5], np.nan_to_num(x[..., 7]))
    np.testing.assert_array_equal(old[..., 6], np.nan_to_num(x[..., 5]))
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, r=ix, x=x, items=np.asarray(items, dtype=str))
    tmp.replace(file)
    return len(ix)


def pull():
    d = development()[0]
    ROOT.mkdir(exist_ok=True)
    jobs = []
    for path, key in sources():
        name = key.replace("/", "_")
        target = OLD / (name + ".npz")
        if not target.exists():
            continue
        ix = np.load(target)["r"]
        assert (d.series.astype(str) + "/" + d.demo).iloc[ix].eq(key).all()
        jobs.append((path, name, d.iloc[ix][["round", "seconds"]].to_numpy(int), ix))
    assert len(jobs) == 81
    with ProcessPoolExecutor(max_workers=3) as pool:
        count = 0
        for j, n in enumerate(pool.map(scan, jobs)):
            count += n
            if j % 5 == 0:
                print(j, count, flush=True)


if __name__ == "__main__" and "--pull" in sys.argv:
    pull()


GUNS = {
    1: "AK-47|M4A4|M4A1-S|Galil AR|FAMAS|AUG|SG 553",
    2: "AWP|SSG 08|SCAR-20|G3SG1",
    3: "Desert Eagle|R8 Revolver",
    4: "P2000|USP-S|Glock-18|Five-SeveN|Dual Berettas|P250|Tec-9|CZ75-Auto",
    5: "MAC-10|MP9|MP7|MP5-SD|P90|PP-Bizon|UMP-45",
    6: "MAG-7|XM1014|Nova|Sawed-Off|M249|Negev",
}
FAMILY = {item: key for key, names in GUNS.items() for item in names.split("|")}


def load(d, r, i):
    """Only the observer and one live ally are selected."""
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    a = np.zeros((len(i), 9, 10), "f")
    b = np.zeros_like(a)
    for name in np.unique(names):
        ix = np.flatnonzero(names == name)
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            rows = f["r"]
            loc = np.searchsorted(rows, r[ix])
            np.testing.assert_array_equal(rows[loc], r[ix])
            x = f["x"]
            peer = rotate(x[:, -1, :, 7] > 0)[loc, i[ix]]
            categories = np.array([FAMILY.get(item, 0) for item in f["items"]])
            for out, k in [(a, i[ix]), (b, peer)]:
                z = x[loc, :, k]
                assert (z[:, :, 7] > 0).all() and np.isfinite(z[:, :, 8]).all()
                out[ix, :, :9] = z
                out[ix, :, 9] = categories[z[:, :, 8].astype(int)]
                unknown = (out[ix, :, 9] == 0) & (z[:, :, 5] > 0)
                if unknown.any():
                    assert set(f["items"][np.unique(z[:, :, 8][unknown]).astype(int)]) == {"Zeus x27"}
    return a, b


def signals(x):
    z = x[:, -1]
    firearm = z[:, 9] > 0
    loaded = (z[:, 5] > 0) & (z[:, 6] == 0) & firearm
    primary = z[:, 3] / 2 - z[:, 0] * 64
    deploy = (z[:, 4] - z[:, 0]) * 64
    delay = np.fmax(primary, deploy)
    assert np.isfinite(delay[loaded]).all()
    wait = np.where(loaded, delay.clip(0, 128), 0)
    swap = x[:, 1:, 8] != x[:, :-1, 8]
    changed = swap.any(1)
    lag = np.where(changed, np.argmax(swap[:, ::-1], axis=1) * 8, 32)
    delta = np.where(loaded, 32 - lag, 0)
    prior = x[:, 0, 9] > 0
    hold = loaded & changed
    family = np.eye(7)[z[:, 9].astype(int)][:, 1:]
    timer = np.c_[wait > 1, wait / 64, wait > 16, wait > 32, wait > 64]
    switch = np.c_[changed, hold, delta / 32, hold & prior, hold & ~prior]
    typeblock = np.c_[family, loaded & (z[:, 9] == 1), loaded & (z[:, 9] == 2)]
    compact = np.c_[wait / 64, wait > 16, hold]
    cycle = np.c_[
        loaded & (np.nan_to_num(deploy) > 1),
        loaded & (primary > 1),
        loaded & (np.nan_to_num(deploy) > 16),
        loaded & (primary > 16),
    ]
    penalty = np.nan_to_num(z[:, 2]).clip(0, 0.3)
    aim = np.c_[penalty * 5, (penalty > 0.02) & loaded, (penalty < 0.005) & loaded]
    return dict(timer=timer, switch=switch, family=typeblock, compact=compact, cycle=cycle, aim=aim), dict(
        wait=wait,
        primary_wait=np.where(loaded, np.nan_to_num(primary).clip(0, 128), 0),
        deploy_wait=np.where(loaded, np.nan_to_num(deploy).clip(0, 128), 0),
        fixed_wait=np.where(hold, 64 - lag, 0),
        delay=delay,
        known=np.isfinite(deploy),
        loaded=loaded,
        changed=changed,
        hold=hold,
        prior=prior,
        lag=lag,
        family=z[:, 9].astype(int),
        reload=z[:, 6] > 0,
    )


def budget(t):
    r = t["r"]
    i = t["i"]
    team = i[:, None] // 5 * 5 + np.arange(5)
    opening = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")
    f = opening[r[:, None], 0, team]
    h = development()[1]
    cur = h[r[:, None], -1, team]

    def group(v):
        return np.c_[v.mean(1), v.min(1), v.max(1), (v >= 0.6).sum(1) / 5, (v < 0.25).sum(1) / 5]

    val = f[:, :, 2] / 5000
    now = cur[:, :, 7] / 5000
    return np.c_[
        val[np.arange(len(r)), i % 5],
        h[r, -1, i, 7] / 5000,
        group(val),
        group(now),
        (cur[:, :, 5] > 0).sum(1),
        cur[:, :, 5].sum(1) / 500,
        cur[:, :, 6].sum(1) / 500,
    ]


def economy(d, t, x, m, y, rows):
    r = t["r"]
    keys = [
        "baseline",
        "family",
        "old_family",
        "peer_family",
        "roster",
        "freeze",
        "self_gear",
        "economy",
        "funded",
        "funded_peer",
        "funded_old",
        "funded_react",
    ]
    pred = fit(d, r, x / 3, y["win"][:, None], {k: m[k] for k in keys})
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")
    first = order[np.unique(seq[order], return_index=True)[1]]
    for scope, ids in dict(all=np.arange(len(r)), one_round=first, changed=np.flatnonzero(t["changed"])).items():
        ci = bootstrap(d, r[ids])
        for a, b in [
            ("roster", "baseline"),
            ("freeze", "roster"),
            ("self_gear", "roster"),
            ("economy", "freeze"),
            ("economy", "self_gear"),
            ("economy", "roster"),
            ("economy", "baseline"),
            ("family", "baseline"),
            ("family", "peer_family"),
            ("family", "old_family"),
            ("funded", "economy"),
            ("funded", "funded_peer"),
            ("funded", "funded_old"),
            ("funded_react", "funded"),
        ]:
            left = (pred[a][ids, 0] - y["win"][ids]) ** 2
            right = (pred[b][ids, 0] - y["win"][ids]) ** 2
            rows.append(
                dict(
                    score="economy",
                    scope=scope,
                    task="win",
                    model=a,
                    ref=b,
                    n=len(ids),
                    loss=left.mean(),
                    baseline=right.mean(),
                    **ci(right - left),
                )
            )


def constrained(d, t, y, p, rows):
    r = t["r"]
    event = np.c_[~y["contact"], y["first"], y["exposed"]]
    scores = {}
    for model in ["baseline", "react", "timer"]:
        z = p[model]["joint"]
        scores[model] = z
        for variant in ("wait", "old_wait", "peer_wait"):
            # Withdraw mass before the timer as if opening hit times were
            # uniform. No actual subsequent discharge timing in this rule.
            factor = (1 - t[variant] / 96).clip(0, 1)
            miss = z[:, 1] * (1 - factor)
            scores[model + "_" + variant] = np.c_[z[:, 0] + miss, z[:, 1] - miss, z[:, 2]]
    for scope, mask in dict(
        all=r >= 0, cooling=t["wait"] > 1, switched=t["hold"], opening=t["late_open"], long=t["wait"] > 32
    ).items():
        ci = bootstrap(d, r[mask])
        for a, b in [
            ("baseline_wait", "baseline"),
            ("react_wait", "react"),
            ("baseline_wait", "timer"),
            ("baseline_wait", "baseline_old_wait"),
            ("baseline_wait", "baseline_peer_wait"),
            ("react", "baseline"),
        ]:
            for metric in ("joint", "net", "first"):

                def err(z, metric=metric, mask=mask):
                    u = z[mask] - event[mask]
                    if metric == "net":
                        return (u[:, 1] - u[:, 2]) ** 2
                    if metric == "first":
                        return u[:, 1] ** 2
                    return (u**2).sum(1)

                left = err(scores[a])
                right = err(scores[b])
                rows.append(
                    dict(
                        score="constrained",
                        scope=scope,
                        model=a,
                        ref=b,
                        task=metric,
                        n=mask.sum(),
                        loss=left.mean(),
                        baseline=right.mean(),
                        **ci(right - left),
                    )
                )
    clock = d.seconds.to_numpy()[r]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + t["i"]
    order = np.argsort(clock, kind="stable")
    for key in ("baseline", "react", "baseline_wait", "react_wait"):
        risk = 1 - scores[key][:, 0]
        qualifying = order[risk[order] >= 0.25]
        ix = qualifying[np.unique(seq[qualifying], return_index=True)[1]]
        rows.append(
            dict(
                score="alert",
                scope="all",
                model=key,
                n=len(ix),
                rate=y["contact"][ix].mean(),
                estimate=risk[ix].mean(),
                miss=(~y["contact"][ix]).sum(),
                early_hit=(y["contact"][ix] & ~t["late"][ix]).sum(),
                first=y["first"][ix].sum(),
                incoming=y["exposed"][ix].sum(),
                **bootstrap(d, r[ix])(y["net"][ix]),
            )
        )
    for key, mask in dict(
        switched=t["hold"] & y["exposed"] & (t["wait"] > 32),
        ready=~t["changed"] & t["loaded"] & y["first"] & (t["wait"] <= 1),
        late=t["hold"] & y["first"],
    ).items():
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        k = ids[0]
        print(
            "example",
            key,
            r[k],
            t["i"][k],
            d.seconds.to_numpy()[r[k]],
            t["wait"][k],
            t["lag"][k],
            t["family"][k],
            y["ticks"][k],
            scores["baseline"][k],
            scores["baseline_wait"][k],
            flush=True,
        )


def inputs(d, t, x, models, small):
    r, i = t["r"], t["i"]
    a, b = load(d, r, i)
    now, meta = signals(a[:, 4:])
    before, oldmeta = signals(a[:, :5])
    other, peermeta = signals(b[:, 4:])
    mine, peer = assemble(d, t)
    assert np.array_equal(mine[:, :, 5], a[:, :, 7])
    action = inventory(mine[:, 4:])
    burst = flash(mine[:, 4:])
    pulse = burst[:, 0] > 0
    t.update(meta)
    t.update(old_wait=oldmeta["wait"], peer_wait=peermeta["wait"])
    t.update(pulse=pulse, armed=action[:, 0] > 0)
    # The compact contact and direction models match the delta study.
    blocks = dict(
        detail=np.c_[x[:, models["recent_visible"]], action, burst],
        clip=np.c_[x[:, small["recent"]], action[:, [0, 1, 2, 6, 7, 8]]],
    )
    variants = dict(baseline=[])
    for prefix, src in [("", now), ("old_", before), ("peer_", other)]:
        for k, z in src.items():
            blocks[prefix + k] = z
            variants[prefix + k] = [prefix + k]
        variants[prefix + "all"] = [prefix + k for k in ["timer", "switch", "family", "aim"]]
    blocks["budget"] = budget(t)
    blocks["hp"] = blocks["budget"][:, -3:]
    blocks["freeze_group"] = blocks["budget"][:, [0, 2, 3, 4, 5, 6]]
    blocks["own"] = blocks["budget"][:, :2]
    blocks["interaction"] = np.c_[
        meta["loaded"] * pulse,
        (meta["wait"] > 16) * pulse,
        meta["hold"] * pulse,
        (meta["wait"] > 16) * t["late_open"],
        meta["hold"] * t["late_open"],
    ]
    variants.update(ready=["timer", "switch"], gun=["timer", "family"], react=["timer", "switch", "interaction"])
    variants.update(
        roster=["hp"],
        freeze=["hp", "freeze_group"],
        self_gear=["hp", "own"],
        economy=["budget"],
        funded=["budget", "family"],
        funded_old=["budget", "old_family"],
        funded_peer=["budget", "peer_family"],
        funded_react=["budget", "family", "timer", "switch", "interaction"],
    )
    n = 0
    cols = {}
    for k, v in blocks.items():
        cols[k] = np.arange(n, n + v.shape[1])
        n += v.shape[1]

    def build(base):
        return {model: np.concatenate([cols[t] for t in [base, *args]]) for model, args in variants.items()}

    return np.column_stack(list(blocks.values())), build("detail"), build("clip")


def predict(d, t, x, m, q, y):
    r = t["r"]
    bundle = fit(d, r, x / 3, np.c_[y["contact"], y["fire"], y["win"], (y["net"] + 1) / 2], m)
    side = identities(d, r, x, q, y["first"].astype(float) - 0.5, y["contact"])
    forecast = {}
    for k, v in bundle.items():
        attack = (side[k] + 0.5).clip(0, 1)
        risk = v[:, 0]
        mix = np.c_[1 - risk, risk * attack, risk * (1 - attack)]
        forecast[k] = dict(
            contact=risk,
            direction=attack,
            net=mix[:, 1] - mix[:, 2],
            joint=mix,
            fire=v[:, 1],
            win=v[:, 2],
            direct=v[:, 3] * 2 - 1,
        )
    return forecast


def tables(d, t, y, p, rows):
    r = t["r"]
    expected = dict(**y, direction=y["first"], joint=np.c_[~y["contact"], y["first"], y["exposed"]], direct=y["net"])
    pairs = [
        (k, "baseline")
        for k in ("switch", "timer", "compact", "cycle", "aim", "family", "ready", "gun", "react", "all")
    ]
    pairs.extend(
        (k, prefix + k) for k in ["switch", "timer", "family", "compact", "all"] for prefix in ["old_", "peer_"]
    )
    pairs.extend([("ready", "timer"), ("ready", "switch"), ("gun", "timer"), ("all", "ready"), ("react", "ready")])
    for name, mask in dict(
        all=r >= 0,
        loaded=t["loaded"],
        hold=t["hold"],
        late=t["late_open"],
        flash=t["pulse"],
        cooling=t["loaded"] & (t["wait"] > 1),
        stable=t["loaded"] & ~t["changed"],
        isolated=t["isolated"],
    ).items():
        for key in ("contact", "direction", "fire", "win", "net", "joint", "direct"):
            keep = mask & y["contact"] if key == "direction" else mask
            if keep.sum() < 40:
                continue
            z = expected[key][keep]
            if name != "all" and key not in ("contact", "net", "direction"):
                continue
            ci = bootstrap(d, r[keep])
            for a, b in pairs:
                if name != "all" and (b != "baseline" or a not in ("timer", "switch", "family", "all")):
                    continue
                if key in ("win", "direct") and b != "baseline":
                    continue
                pa = p[a][key][keep]
                pb = p[b][key][keep]
                err = ((pa - z) ** 2).reshape(len(z), -1).sum(1)
                ref = ((pb - z) ** 2).reshape(len(z), -1).sum(1)
                rows.append(
                    dict(
                        score="loss",
                        scope=name,
                        task=key,
                        model=a,
                        ref=b,
                        n=keep.sum(),
                        loss=err.mean(),
                        baseline=ref.mean(),
                        rate=z.mean() if z.ndim == 1 else np.nan,
                        estimate=pa.mean() if z.ndim == 1 else np.nan,
                        **ci(ref - err),
                    )
                )


def audit(d, t, y, p, rows):
    r = t["r"]
    loaded = t["loaded"]
    delay = t["wait"]
    held = t["hold"]
    clock = delay > 1
    masks = dict(
        all=r >= 0,
        loaded=loaded,
        other=~loaded,
        missing=loaded & ~t["known"],
        early=held & (t["lag"] >= 16),
        late=held & (t["lag"] < 16),
        retain=loaded & ~t["changed"],
        acquire=held,
        gun_to_gun=held & t["prior"],
        drawn=held & ~t["prior"],
        cool=loaded & clock,
        ready=loaded & ~clock,
        held_cool=held & clock,
        held_ready=held & ~clock,
        retained_cool=loaded & ~held & clock,
        retained_ready=loaded & ~held & ~clock,
        pulse_ready=t["pulse"] & loaded & ~clock,
        pulse_cool=t["pulse"] & loaded & clock,
        opening_cool=t["late_open"] & loaded & clock,
        opening_ready=t["late_open"] & loaded & ~clock,
    )
    for j in GUNS:
        masks[f"family_{j}"] = loaded & (t["family"] == j)
    for lo, hi in [(-1, 1), (1, 8), (8, 16), (16, 32), (32, 48), (48, 64), (64, 128)]:
        masks[f"ticks_{lo}_{hi}"] = loaded & (delay > lo) & (delay <= hi)
    for scope, m in masks.items():
        if m.sum() < 10:
            continue
        obs = y["net"][m]
        rows.append(
            dict(
                score="audit",
                scope=scope,
                n=m.sum(),
                rate=y["contact"][m].mean(),
                estimate=p["timer"]["contact"][m].mean(),
                baseline=p["baseline"]["contact"][m].mean(),
                first=y["first"][m].sum(),
                incoming=y["exposed"][m].sum(),
                death=y["death"][m].sum(),
                kill=y["kill"][m].sum(),
                too_soon=((y["ticks"] < t["delay"] - 1) & m & y["fire"] & loaded).sum(),
                fired=y["fire"][m].sum(),
                early_fire=(y["ticks"][m] <= 16).sum(),
                early_hit=y["quick"][m].sum(),
                **bootstrap(d, r[m])(obs),
            )
        )


def short(d, t, x, models, y, rows):
    """Is the currently reported wait more useful than previous waits?"""
    r = t["r"]
    horizon = np.array([16, 32, 48, 64, 96])
    fired = y["ticks"][:, None] <= horizon
    pred = fit(d, r, x / 3, fired, {k: models[k] for k in ("baseline", "timer", "react")})
    for who in ("wait", "old_wait", "peer_wait", "primary_wait", "deploy_wait", "fixed_wait"):
        veto = t[who][:, None] > horizon + 1
        pred[who] = pred["baseline"] * ~veto
        for j, length in enumerate(horizon):
            cut = veto[:, j]
            if not cut.any():
                continue
            rows.append(
                dict(
                    score="mask",
                    scope="all",
                    task=f"fire_{length}",
                    model=who,
                    n=cut.sum(),
                    fired=fired[cut, j].sum(),
                    rate=fired[cut, j].mean(),
                    estimate=pred["baseline"][cut, j].mean(),
                    series=d.series.iloc[r[cut]].nunique(),
                )
            )
    for group, mask in dict(all=r >= 0, cooling=t["wait"] > 1, switched=t["hold"]).items():
        ci = bootstrap(d, r[mask])
        for j, length in enumerate(horizon):
            for model, ref in [
                ("wait", "baseline"),
                ("wait", "old_wait"),
                ("wait", "primary_wait"),
                ("wait", "deploy_wait"),
                ("wait", "fixed_wait"),
                ("wait", "peer_wait"),
                ("wait", "timer"),
                ("wait", "react"),
                ("react", "baseline"),
            ]:
                truth = fired[mask, j]
                estimate = pred[model][mask, j]
                loss = (estimate - truth) ** 2
                baseline = (pred[ref][mask, j] - truth) ** 2
                rows.append(
                    dict(
                        score="short",
                        scope=group,
                        task=f"fire_{length}",
                        model=model,
                        ref=ref,
                        n=len(truth),
                        rate=truth.mean(),
                        estimate=estimate.mean(),
                        loss=loss.mean(),
                        baseline=baseline.mean(),
                        **ci(baseline - loss),
                    )
                )


def main():
    d, t, x, m, q, y = prepare()
    a, models, small = inputs(d, t, x, m, q)
    assert np.isfinite(a).all()
    r, i = t["r"], t["i"]
    f = np.load(OUT / "nextfire-local.npy")[r, i]
    assert ((f == 0) | (f > 32)).all()
    y.update(
        ticks=np.where(f > 32, f - 32, 999),
        fire=(f > 32) & (f <= 128),
        win=d.win.to_numpy()[r] == (i < 5),
        net=y["first"].astype(float) - y["exposed"],
        quick=y["first"] & ~t["late"],
    )
    p = predict(d, t, a, models, small, y)
    rows = []
    short(d, t, a, models, y, rows)
    tables(d, t, y, p, rows)
    audit(d, t, y, p, rows)
    economy(d, t, a, models, y, rows)
    constrained(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "estuaryview.csv", index=False, float_format="%.9g")


if __name__ == "__main__" and "--pull" not in sys.argv:
    main()
