"""Arfvedsonite. Which clocks predict fire, survival and round results?

Development preplant wound +2 s. Retain every Crocidolite wounded
slot alive at each pause and take its latest eligible hit. Distinct
uses the earliest occurrence of a round, slot, hit-tick combination.
First keeps the first eligible pause per round, with lower slot as
tie break. Observations overlap. Future shot, damage, kill and death
ticks serve only as scoring or training targets, truncated at round
end. Win is the victim's side winning. Round is always a T forecast.

Read all ten active slots at pause and 16, 32 and 64 ticks earlier.
Check health and ammo against the independent grid. Store this local
extract in BRAUNITE_CACHE, no account IDs. Use game_time to convert
the primary counter at 128 per second and the switch timer in seconds
to 64 Hz demo ticks. Take the larger, clipping to [0,128] and treating
missing timers as zero. Loaded requires a named firearm, positive
ammo and no reload flag. Complete requires both timers present too.
Ready allows at most one tick of delay. This proxy cannot establish
a physical lockout, intent, awareness or causation. Utility is the
selected item and does not establish a throw. Spent is one of zero
to two rounds after a same-name decline over 16 ticks.

Fit separate ridge least squares for shot by ticks 16 and 32, gun
damage dealt by 64, gun kill by 128, death by 128 and 320, and round
win. Fit scalings on the train fold only, std floor .12 and ridge
250. Clip predictions to [.005,.995]. Strict excludes event, both
teams and map. Teams permits map and Maps excludes only the map.
Whole series intervals condition on fixed predictions and omit model
selection uncertainty. Repeated development comparisons informed
these choices. No validation or independent confirmation outcomes.

Scene includes team resources, injury history, aim, visibility proxy,
motion and recent fire. Gear adds readiness indicators and ammo.
Role adds item classes and changes. Mechanics adds recent shooting
state including recoil. Geometry adds direct danger and opportunity.
Loaded weights threats by gun state without timers. Available adds
interactions with recent shooting. Gated adds estimated timers,
ready-weighted threats and interactions with the recent burst.
Shift uses earlier clocks. Peer_all uses a living teammate's clocks
where possible. Peer and Recent change the timers in threat weights
only. Full omits the extra controls and interactions from Gated.
Deep gives a second five-second mortality baseline from Columbite.
Transfer adds half the Full minus Role probability shift to Deep.

Alert uses a held shot probability threshold. One keeps the earliest
crossing in each round. Lead is the median time to a matching shot.
A later shot need not target the source. Round tests use all pauses
on reconstructed Riebeckite Stance predictions. Signed additions
are T minus CT log odds. Shield penalizes unready living players
by .55 times site weight times exp(-nearest rival distance/650),
plus .1 for reloading. This was selected on development. Shield_old
uses availability 16 ticks earlier. Shield_wrong rotates it among
living teammates. Shield_loaded omits the estimated attack wait.
A forecast based on estimates of
unseen opponents belongs only in spectator replay analysis.
"""

import time

import crocidolitevalue16 as c
import numpy as np
import pandas as pd
import riebeckitevalue16 as rb
from braunitestage16 import CACHE
from columbitecompare16 import FILE as DEEP
from columbitecompare16 import groups
from competition16 import degrees
from estuarygun16 import COLS, DemoParser, sources

FILE = c.OUT / "arfvedsonitevalue.csv"
RAW = CACHE / "arfvedsonitevalue-clock-local.npz"


def arsenal(z, frame):
    if RAW.exists():
        with np.load(RAW) as f:
            for k in ("r", "tick"):
                np.testing.assert_array_equal(f[k], z[k])
            x, code, names = f["x"], f["code"], f["items"]
        np.testing.assert_array_equal(np.nan_to_num(x[:, :, :, 10]), z["x"][:, :, :, 5])
        np.testing.assert_array_equal(np.nan_to_num(x[:, :, :, 8]), z["x"][:, :, :, 8])
        return x, names[code]
    begin = time.monotonic()
    with np.load(c.OUT / "refugegrid-local.npz") as f:
        starts = f["start"][z["ix"]]
    keys = (frame.series.astype(str) + "/" + frame.demo).to_numpy()
    groups = pd.Series(keys).groupby(keys).indices
    lookup = {k: p for p, k in sources() if k in groups}
    assert len(groups) == len(lookup) == 83
    ticks = z["tick"][:, None] - np.array([0, 16, 32, 64])
    assert (ticks >= starts[:, None]).all()
    x = np.empty((*ticks.shape, 10, len(COLS)), "f")
    items = np.empty(x.shape[:3], "U48")
    for i, (k, idx) in enumerate(groups.items(), 1):
        start = starts[idx]
        t = ticks[idx]
        parser = DemoParser(str(lookup[k]))
        tab = parser.parse_ticks(
            ["team_num", "active_weapon_name", *COLS], ticks=np.unique(np.r_[start, t.ravel()]).tolist()
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for s in np.unique(start):
            fi = tab.loc[s]
            order = [j for team in (2, 3) for j in sorted(fi.index[(fi.team_num == team) & (fi.health > 0)])]
            assert len(order) == 10
            ids = idx[start == s]
            state = tab.reindex(pd.MultiIndex.from_product([ticks[ids].ravel(), order]))
            x[ids] = state[COLS].to_numpy(dtype="f", na_value=np.nan).reshape(-1, 4, 10, len(COLS))
            items[ids] = state.active_weapon_name.fillna("").str.lower().to_numpy().reshape(-1, 4, 10)
        for u, v in [(10, 5), (8, 8)]:
            np.testing.assert_array_equal(np.nan_to_num(x[idx, :, :, u]), z["x"][idx, :, :, v])
        if i % 5 == 1:
            print(i, k, round(time.monotonic() - begin, 2), flush=True)
    code, words = pd.factorize(items.ravel(), sort=True)
    print(words)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(
        RAW,
        tick=z["tick"],
        r=z["r"],
        x=x,
        code=code.reshape(items.shape).astype("i2"),
        items=np.asarray(words, dtype=str),
    )
    return x, items


def extract():
    z = c.sample()
    frame = c.development()[0].iloc[z["r"]].reset_index(drop=True)
    x, items = arsenal(z, frame)
    rb.classes(items)


def labels(z):
    with np.load(c.OUT / "popfire-local.npz") as bank:
        row, e = c.window(bank["events"], z["r"], z["tick"], 320)
    _, tick, i, j, g, kind, damage = e.T
    gap = tick - z["tick"][row]
    assert ((gap > 0) & (gap <= 320)).all()

    def lag(flag, person=i):
        m = flag & (person >= 0)
        w = np.full(z["live"].shape, 999)
        np.minimum.at(w, (row[m], person[m]), gap[m])
        return w

    opposing = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (g == 1)
    shot = lag((kind == 2) & (g == 1))
    hit = lag(opposing & (kind == 0) & (damage > 0))
    kill = lag(opposing & (kind == 1))
    death = lag(kind == 1, j)
    _, check = c.labels(z)
    np.testing.assert_array_equal(death, check)
    return shot, hit, kill, death


def state(z, x, items):
    # Convert the primary counter to demo ticks, then use only nonnegative waits.
    cat = rb.classes(items)
    gun = (cat >= 4) & (cat <= 7)
    ammo = np.nan_to_num(x[..., 8])
    reload = x[..., 9] > 0
    loaded = gun & (ammo > 0) & ~reload
    primary = x[..., 3] / 2.0 - x[..., 0] * 64
    deploy = (x[..., 4] - x[..., 0]) * 64.0
    delay = np.maximum(np.nan_to_num(primary), np.nan_to_num(deploy)).clip(0, 128)
    gap = (x[..., 0] - x[..., 6]) * 64
    recoil = np.nan_to_num(x[..., 5]).clip(0, 10) / 10
    count = np.nan_to_num(x[..., 1]).clip(0, 10) / 10
    penalty = np.nan_to_num(x[..., 2]).clip(0, 1)
    shot_recent = np.exp(-np.nan_to_num(gap, nan=999).clip(0, 256) / 16)
    valid = loaded & np.isfinite(primary) & np.isfinite(deploy)
    print("timers", int(loaded.sum()), int(valid.sum()), np.quantile(delay[valid], [0, 0.5, 0.8, 0.9, 1]))
    ready = loaded & (delay <= 1)
    live = z["live"]
    swap = c.rotate(live)
    rows = np.arange(len(x))[:, None]
    current = z["x"][:, 0]
    angle = np.exp(-degrees(current) / 15)
    seen = z["seen"][:, 0] & (current[:, :, 14, None] <= 0)
    grid = seen * angle
    facing = grid.max(2)
    exposed = grid.max(1)
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    awake = live[:, :, None] & live[:, None] & rival
    dist = c.norm(current[:, :, None, :3] - current[:, None, :, :3])
    close = (np.exp(-dist / 650) * awake).max(2)
    aim = (np.exp(-dist / 800) * awake * angle).max(2)
    _, _, site, p = c.reserves(z)
    near = np.exp(-site / 1100) * np.abs(2 * p - 1)[:, None]
    hp = current[:, :, 5] / 100
    mag = ammo[:, 0]
    difference = mag - ammo[:, 1]
    changed = items[:, 0] != items[:, 1]
    shot = np.exp(-z["activity"][:, :, 0] / 14.0)
    speed = c.norm(current[:, :, :2] - z["x"][:, 1, :, :2]) / 55
    size = live.reshape(-1, 2, 5).sum(2)
    force = (live * hp).reshape(-1, 2, 5).sum(2)
    own = np.arange(10) // 5

    def block(*lst):
        return np.stack(np.broadcast_arrays(*lst), axis=-1).astype(float)

    base = block(
        own,
        size[:, own],
        size[:, 1 - own],
        force[:, own],
        force[:, 1 - own],
        hp,
        hp < 0.35,
        current[:, :, 6] / 100,
        current[:, :, 7] / 4500,
        current[:, :, 10],
        current[:, :, 11],
        current[:, :, 14] > 0,
        z["kit"][:, :, 0],
        speed.clip(0, 1.2),
        shot,
        shot > 0.8,
        z["activity"][:, :, 1] < 32,
        z["activity"][:, :, 3] < 64,
        np.exp(-z["activity"][:, :, 2] / 48),
        facing,
        exposed,
        close,
        aim,
        seen.any(2),
        seen.any(1),
        z["seen"][:, 1].any(2),
        near,
        z["sec"][:, None] / 115,
    )

    def inventories(at):
        # A prior snapshot gets the same lag spacing for changes over 16 ticks.
        fn = cat[:, at]
        m = ammo[:, at]
        isgun = gun[:, at]
        switch = items[:, at] != items[:, at + 1]
        low = isgun & (m < 3)
        decrease = (m < ammo[:, at + 1]) & ~switch
        gear = block(isgun, m > 0, reload[:, at], low, m.clip(0, 30) / 30)
        role = block(
            fn == 1,
            fn == 2,
            fn == 3,
            fn == 4,
            fn == 5,
            fn == 6,
            switch,
            ~switch & decrease,
            low & decrease,
            reload[:, at] & ~reload[:, at + 1],
            switch & isgun,
        )
        d = delay[:, at]
        available = ready[:, at]
        time = block(
            available,
            loaded[:, at] & (d <= 8),
            loaded[:, at] & (d <= 16),
            loaded[:, at] & (d <= 32),
            np.exp(-d / 10) * loaded[:, at],
            np.exp(-d / 48) * isgun,
            np.nan_to_num(deploy[:, at]).clip(0, 64) / 64,
            np.nan_to_num(primary[:, at]).clip(0, 64) / 64,
            available & ~ready[:, at + 1],
        )
        fight = block(recoil[:, at], count[:, at], penalty[:, at], shot_recent[:, at], np.nan_to_num(x[:, at, :, 7]))
        return dict(gear=gear, role=role, clock=time, fight=fight)

    current_input = inventories(0)
    prior = inventories(1)
    shifted = {k: w[rows, swap] for k, w in current_input.items()}

    def zone(at, peer=False, version="actual"):
        available = loaded[:, at] * np.exp(-delay[:, at] / 12.0)
        if peer:
            available = available[rows, swap]
        if version == "bare":
            available = live * 1.0
        if version == "loaded":
            available = loaded[:, at] * 1.0
        if version == "wrong":
            available = loaded[:, at] * np.exp(-delay[rows, at, swap] / 12.0)
        if version == "lag":
            available = loaded[:, at] * np.exp(-delay[:, 1] / 12.0)
        loss = (grid * available[:, :, None]).max(1)
        attack = facing * available
        cover = (angle * awake * available[:, :, None] * np.exp(-dist / 750)).max(1)
        return block(loss, attack, cover, available * exposed, available * close, available * near)

    panel = dict(
        base=base,
        zone=zone(0),
        latezone=zone(1),
        wrongzone=zone(0, True),
        bare=zone(0, False, "bare"),
        armed=zone(0, False, "loaded"),
        lagtime=zone(0, False, "lag"),
        wrongtime=zone(0, False, "wrong"),
    )
    panel.update(current_input)

    def cadence(t):
        fast = loaded[:, 0] & (t > 1) & (t <= 8)
        slow = loaded[:, 0] & (t > 16)
        middle = loaded[:, 0] & (t > 8) & (t <= 16)
        return block(
            fast * shot,
            fast * recoil[:, 0],
            fast * exposed,
            fast * facing,
            slow * shot,
            slow * exposed,
            slow * facing,
            middle * shot,
            (1 - loaded[:, 0] * np.exp(-t / 16)) * shot,
            (~loaded[:, 0]) * exposed,
            ~loaded[:, 0] * facing,
            fast * count[:, 0],
        )

    panel["burst"] = cadence(delay[:, 0])
    panel["old_burst"] = cadence(delay[:, 1])
    panel["wrong_burst"] = cadence(delay[rows, 0, swap])
    panel["dry"] = block(
        loaded[:, 0] * shot,
        loaded[:, 0] * recoil[:, 0],
        loaded[:, 0] * exposed,
        loaded[:, 0] * facing,
        (~loaded[:, 0]) * shot,
        (~loaded[:, 0]) * exposed,
        (~loaded[:, 0]) * facing,
        shot * exposed,
    )

    panel.update({"old_" + k: w for k, w in prior.items()})
    panel.update({"wrong_" + k: w for k, w in shifted.items()})
    info = dict(
        gun=gun[:, 0],
        utility=cat[:, 0] == 2,
        knife=cat[:, 0] == 1,
        bomb=cat[:, 0] == 3,
        prior_ready=ready[:, 1],
        prior_reload=reload[:, 1],
        complete=valid[:, 0],
        loaded=loaded[:, 0],
        reload=reload[:, 0],
        empty=gun[:, 0] & (mag == 0),
        last=gun[:, 0] & (mag > 0) & (mag < 3),
        spent=gun[:, 0] & (mag < 3) & ~changed & (difference < 0),
        changed=changed,
        ready=ready[:, 0],
        soon=loaded[:, 0] & (delay[:, 0] > 1) & (delay[:, 0] <= 16),
        delayed=loaded[:, 0] & (delay[:, 0] > 16),
        new=ready[:, 0] & ~ready[:, 1],
        now_blocked=~ready[:, 0] & ready[:, 1],
        swap=swap != np.arange(10),
        threat=exposed > 0.05,
        saw=seen.any(2),
        near=near > 0.25,
        pressure=close > 0.4,
        held_utility=(cat[:, 0] == 2) & ~changed,
        to_gun=changed & gun[:, 0],
        from_gun=changed & gun[:, 1] & ~gun[:, 0],
    )
    series = dict(
        wait=delay[:, 0],
        old=delay[:, 1],
        peer=delay[rows, 0, swap],
        near=near,
        mag=mag,
        primary=primary[:, 0],
        deploy=deploy[:, 0],
        angle=exposed,
        offense=facing,
        close=close,
    )
    assert all(np.isfinite(h).all() for h in panel.values())
    return panel, info, series


def actors(z, d):
    # Keep the most recent occurrence of each wounded slot at the pause.
    key = 10 * d["r"] + d["v"]
    loc = np.lexsort((d["dt"], key))
    chosen = loc[np.unique(key[loc], return_index=True)[1]]
    r, v, j, delta = [d[k][chosen] for k in ("r", "v", "j", "dt")]
    assert (z["live"][r, v]).all()
    first = np.zeros(len(r), bool)
    ident = np.column_stack([z["r"][r], v, z["tick"][r] - delta])
    first[np.unique(ident, axis=0, return_index=True)[1]] = True
    extras = np.column_stack(
        [
            delta / 128,
            z["live"][r, j],
            d["fresh"][chosen],
            d["old"][chosen],
            d["end"][chosen],
            d["start"][chosen],
            d["turn"][chosen],
            d["arc"][chosen],
            d["short"][chosen],
        ]
    )
    print("victims", len(v), len(np.unique(r)), first.sum())
    return r, v, j, delta, extras, first


def designs(panel, roles):
    r, v, j, dt, extra, first = roles
    block = {k: w[r, v] for k, w in panel.items()}
    base = np.column_stack([extra, block["base"]])
    data = dict(base=base)
    # All controls retain basic own gear. Wrong-clock shifts readiness and
    # readiness interactions while keeping the correct observed weapon role.
    formats = dict(
        scene=(),
        gear=("gear",),
        role=("gear", "role"),
        clock=("gear", "role", "clock"),
        zone=("gear", "role", "clock", "zone"),
        mechanics=("gear", "role", "fight"),
        full=("gear", "role", "fight", "clock", "zone"),
        wrong=("gear", "role", "fight", "wrong_clock", "wrongzone"),
        lag=("gear", "role", "fight", "old_clock", "latezone"),
        peer_item=("gear", "wrong_role", "fight", "clock", "zone"),
        old_item=("gear", "old_role", "fight", "clock", "zone"),
        blind=("gear", "fight", "clock", "zone"),
        geometry=("gear", "role", "fight", "bare"),
        loaded=("gear", "role", "fight", "bare", "armed"),
        available=("gear", "role", "fight", "bare", "armed", "dry"),
        gated=("gear", "role", "fight", "bare", "armed", "dry", "clock", "zone", "burst"),
        cohort=("gear", "role", "fight", "bare", "armed", "dry", "clock", "zone"),
        current=("gear", "role", "fight", "bare", "armed", "dry", "clock", "burst"),
        peer=("gear", "role", "fight", "bare", "armed", "dry", "clock", "wrongtime", "burst"),
        peer_all=("gear", "role", "fight", "bare", "armed", "dry", "wrong_clock", "wrongtime", "wrong_burst"),
        shift=("gear", "role", "fight", "bare", "armed", "dry", "old_clock", "lagtime", "old_burst"),
        recent=("gear", "role", "fight", "bare", "armed", "dry", "clock", "lagtime", "burst"),
        old_all=("gear", "old_role", "old_fight", "old_clock", "latezone"),
        wrong_all=("gear", "wrong_role", "wrong_fight", "wrong_clock", "wrongzone"),
    )
    data.update({k: block[k] for form in formats.values() for k in form})
    n = 0
    ids = {}
    for k, array in data.items():
        ids[k] = np.arange(n, n + array.shape[1])
        n += array.shape[1]
    columns = {k: np.concatenate([ids[l] for l in ("base", *form)]) for k, form in formats.items()}
    return np.column_stack(list(data.values())), columns


def fit(x, cols, y, cv, r):
    # Ridge least-squares shares training sufficient statistics for all targets.
    # Center and scale only on each fold's training population.
    pred = {k: np.zeros_like(y, dtype=float) for k in cols}
    for train, test in zip(*cv, strict=True):
        assert not (train & test).any()
        a, b = train[r], test[r]
        if not b.any():
            continue
        raw = x[a]
        mu = raw.mean(0)
        width = raw.std(0).clip(0.12)
        train_x = (raw - mu) / width
        hold = (x[b] - mu) / width
        m = y[a].mean(0)
        mat = train_x.T @ train_x + 250 * np.eye(x.shape[1])
        target = train_x.T @ (y[a] - m)
        for k, idx in cols.items():
            co = np.linalg.solve(mat[np.ix_(idx, idx)], target[idx])
            pred[k][b] = (m + hold[:, idx] @ co).clip(0.005, 0.995)
    assert all((p > 0).all() for p in pred.values())
    return pred


def observations(rows, z, frame, roles, info, series, truth):
    r, v, j, dt, extras, first = roles
    shot, hit, kill, death = (t[r, v] for t in truth)
    records = dict(
        shot16=shot <= 16,
        shot32=shot <= 32,
        hit64=hit <= 64,
        kill128=kill <= 128,
        death128=death <= 128,
        death320=death <= 320,
        win=z["win"][r] == (v < 5),
    )
    indicators = {k: m[r, v] for k, m in info.items()}
    indicators.update(
        all=np.ones(len(v), bool),
        fresh=extras[:, 2] > 0,
        anchor=dt == 128,
        moved=extras[:, 4] > 0.1,
        distinct=first,
        living=z["live"][r, j],
    )
    loaded = indicators["loaded"]
    for mask in ("threat", "pressure"):
        indicators[mask + "_ready"] = indicators[mask] & indicators["ready"]
        indicators[mask + "_delayed"] = indicators[mask] & indicators["delayed"]
    for scope, keep in [("all", np.ones(len(v), bool)), ("distinct", first)]:
        rates = np.column_stack(list(records.values()))
        for tag, flag in indicators.items():
            use = keep & flag
            if use.sum() < 20:
                continue
            sub = frame.iloc[r[use]]
            band = c.intervals(sub, np.ones(len(sub)), rates[use])
            for i, outcome in enumerate(records):
                rows.append(
                    dict(
                        split="observed",
                        scope=scope,
                        task=outcome,
                        model=tag,
                        n=use.sum(),
                        rounds=len(np.unique(z["r"][r[use]])),
                        positive=int(rates[use, i].sum()),
                        score=rates[use, i].mean(),
                        series_low=band["series_low"][i],
                        series_high=band["series_high"][i],
                        series_n=band["series_n"][i],
                    )
                )
    for tag in ("wait", "old", "peer"):
        value = series[tag][r, v]
        for lo, hi in [(-1, 1), (1, 8), (8, 16), (16, 32), (32, 64), (64, 128), (16, 128)]:
            use = loaded & (value > lo) & (value <= hi)
            if not use.any():
                continue
            rows.append(
                dict(
                    split="audit",
                    scope=tag,
                    task="attack_clock",
                    model="loaded",
                    n=use.sum(),
                    lo=lo,
                    hi=hi,
                    early=(shot[use] < value[use] - 1).sum(),
                    positive=(shot[use] <= 16).sum(),
                    shot64=(shot[use] <= 64).sum(),
                    score=(shot[use] <= 16).mean(),
                )
            )
    return records, indicators


def measure(rows, z, frame, s, roles, records, indicators, fits):
    r, v, j, dt, extra, first = roles
    for col, (key, truth) in enumerate(records.items()):
        bank = {k: q[:, col] for k, q in fits.items()}
        if key == "death320":
            deep = c.gather(DEEP, z, s)["deep"][:, 36:46][r, v]
            bank["deep"] = deep
            bank["transfer"] = (deep + 0.5 * (bank["full"] - bank["role"])).clip(0.005, 0.995)
        if key == "shot16":
            # A held primary cannot fire through the predicted lockout. Keep
            # changed weapons in this diagnostic so violations stay countable.
            bank["rule"] = bank["gated"] * (~indicators["delayed"])
        c.assess(rows, dict(r=z["r"][r]), frame.iloc[r], s, key, truth, bank, ["gated"])
        c.assess(
            rows,
            dict(r=z["r"][r]),
            frame.iloc[r],
            s,
            key + "-plain",
            truth,
            {k: bank[k] for k in ("scene", "gear", "role", "geometry", "loaded", "mechanics", "wrong", "lag", "full")},
            ["full"],
        )
        if key == "death320":
            c.assess(
                rows,
                dict(r=z["r"][r]),
                frame.iloc[r],
                s,
                key,
                truth,
                {k: bank[k] for k in ("full", "transfer", "deep")},
                ["transfer"],
            )
        if key not in ("shot16", "death128", "death320", "win") or s != "strict":
            continue
        for tag in (
            "complete",
            "loaded",
            "threat",
            "utility",
            "changed",
            "reload",
            "fresh",
            "distinct",
            "swap",
            "anchor",
            "last",
            "pressure",
        ):
            mask = indicators[tag]
            if mask.sum() < 30:
                continue
            names = ["gear", "role", "full", "gated", "available", "shift", "peer_all"]
            if key == "death320":
                names.extend(["deep", "transfer"])
            c.assess(
                rows,
                dict(r=z["r"][r[mask]]),
                frame.iloc[r[mask]],
                s,
                key + "_" + tag,
                truth[mask],
                {k: bank[k][mask] for k in names},
                ["gated"],
            )


def experiment(full=False):
    start = time.monotonic()
    z, frame, bank, d, g, f, relay = rb.background()
    rows = []
    x, items = arsenal(z, frame)
    panel, info, series = state(z, x, items)
    roles = actors(z, d)
    r, v, j, dt, extra, first = roles
    truth = labels(z)
    records, indicators = observations(rows, z, frame, roles, info, series, truth)
    inputs, cols = designs(panel, roles)
    values = np.column_stack(list(records.values()))
    splits = dict(groups(c.development()[0], dict(r=z["r"], frame=frame)))
    print("actors", inputs.shape, values.mean(0), round(time.monotonic() - start, 1))
    for row in rows:
        if row["split"] == "audit" and row["scope"] == "wait":
            print("clock", row)
    if full:
        bases = rb.bases(z, frame, relay)
        stance = rb.updates(z, d, g, f)["stance"]
        blink = pd.read_csv(rb.FILE)
    for s, cv in splits.items():
        fits = fit(inputs, cols, values, cv, r)
        measure(rows, z, frame, s, roles, records, indicators, fits)
        print("fit", s, round(time.monotonic() - start, 2))
        if s == "strict":
            for key, pred in fits.items():
                print(key, ((pred - values) ** 2).mean(0).round(6))
        if not full:
            break
        base = c.perturb(bases[s], bank["only_pressure"] + stance)
        old = blink.query("split == @s & scope == 'all' & task == 'screen' & model == 'stance' & ref == 'flank'").iloc[
            0
        ]
        np.testing.assert_allclose(((base - z["win"]) ** 2).mean(), old.score, atol=1e-9, rtol=0)
        pricing(rows, z, frame, s, base, roles, info, series, fits, items, truth)
    if full:
        pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")
    print("elapsed", round(time.monotonic() - start, 2))


def pricing(rows, z, frame, s, base, roles, info, series, fits, items, truth):
    r, v, j, dt, extra, first = roles
    y = z["win"]
    actor = np.zeros_like(z["live"])
    actor[r, v] = True
    n = len(y)

    def pool(w):
        return np.bincount(r, weights=c.SIGN[v] * w, minlength=n)

    def total(w):
        return (w * z["live"]) @ c.SIGN

    def change(x, k, ref="role"):
        # Fixed transfer of the predicted local change. No held outcomes enter.
        return x[:, k] - fits[ref][:, k]

    delta = {}
    for name in ("full", "wrong", "lag", "wrong_all", "old_all", "mechanics", "clock", "zone", "blind", "peer_item"):
        p = fits[name]
        win = change(p, 6)
        survival = -change(p, 5)
        shot = change(p, 0)
        near = change(p, 2) - change(p, 4)
        delta[name + "_direct"] = pool(2 * win)
        delta[name + "_survival"] = pool(1.25 * survival)
        delta[name + "_tactical"] = pool(near)
        delta[name + "_shot"] = pool(0.4 * shot)
    current = info["ready"]
    activity = info["loaded"] * np.exp(-series["wait"] / 12.0)
    low = info["empty"] | info["last"]
    exposed = series["angle"]
    site = series["near"]
    for k, flag in dict(
        ready=current,
        fast=activity,
        depleted=low,
        reload=info["reload"],
        bolt=info["delayed"],
        switch=info["changed"],
        utility=info["utility"],
        knife=info["knife"],
        held=info["held_utility"],
        new=info["new"],
        late=info["now_blocked"],
        waiting=(~current) * series["close"],
        open=activity * exposed,
        opportunity=activity * series["offense"],
        risky=(1 - activity) * exposed,
        recovered=info["new"] * series["close"],
        early=info["changed"] * site,
    ).items():
        delta["live_" + k] = total(0.1 * flag)
        delta["actor_" + k] = total(0.2 * flag * actor)
        delta["site_" + k] = total(0.55 * flag * site)
    for name in ("live", "actor", "site"):
        for key in ("ready", "depleted", "reload", "utility", "bolt", "waiting", "switch", "risky", "late", "knife"):
            delta[name + "_reverse_" + key] = -delta[name + "_" + key]
    # Temporary candidate scores together with interpolation and inversion.
    for k in ["full_direct", "full_survival", "full_tactical", "full_shot"]:
        delta["mild_" + k] = 0.5 * delta[k]
        delta["reverse_" + k] = -delta[k]
    # Timing and identity controls keep the site, range and roster fixed.
    peer = c.rotate(z["live"])
    a = np.arange(len(y))[:, None]

    def ready_price(prepared, reload, flag=1.0):
        return total((-0.55 * site * series["close"] * (~prepared) - 0.10 * reload) * flag)

    mod = ready_price(current, info["reload"])
    delta.update(
        shield=mod,
        shield_half=0.5 * mod,
        shield_more=1.5 * mod,
        shield_reverse=-mod,
        shield_wrong=ready_price(current[a, peer], info["reload"][a, peer]),
        shield_old=ready_price(info["prior_ready"], info["prior_reload"]),
        shield_loaded=ready_price(info["loaded"], info["reload"]),
        shield_allow8=ready_price(info["loaded"] & (series["wait"] <= 8), info["reload"]),
        shield_allow16=ready_price(info["loaded"] & (series["wait"] <= 16), info["reload"]),
        shield_victim=ready_price(current, info["reload"], actor),
        shield_others=ready_price(current, info["reload"], ~actor),
        shield_quiet=ready_price(current, info["reload"], ~info["saw"]),
        shield_noreload=ready_price(current, 0.0),
        shield_notimer=ready_price(info["gun"], info["reload"]),
        shield_onlygun=ready_price(current, info["reload"], info["gun"]),
        shield_non=ready_price(current, info["reload"], ~info["gun"]),
        shield_only_utility=ready_price(current, info["reload"], info["utility"]),
        shield_knife=mod + delta["site_knife"],
        shield_base=total(-0.55 * site * series["close"]),
        shield_steady=ready_price(info["loaded"] & ~info["changed"], info["reload"]),
    )
    for key in ("gated", "shift", "peer_all"):
        diff = fits[key] - fits["available"]
        for col, weight in zip([0, 2, 4, 5, 6], [0.4, 0.8, -1.25, -1.25, 2.0], strict=True):
            delta[key + "_" + str(col)] = pool(weight * diff[:, col])
    forecast = {k: c.perturb(base, w) for k, w in delta.items()}
    forecast.update(stance=base)
    if s == "strict":
        print("rank", sorted((round(float(np.mean((p - y) ** 2)), 8), k) for k, p in forecast.items())[:25])
    c.assess(rows, z, frame, s, "round", y, forecast, ["stance"])
    c.equal(rows, z, frame, s, forecast, "stance")
    controls = {k: p for k, p in forecast.items() if k.startswith("shield") or k in ("stance", "live_reverse_reload")}
    c.assess(rows, z, frame, s, "round", y, controls, ["shield"])
    c.equal(rows, z, frame, s, controls, "shield")
    if s == "strict":
        review(rows, z, frame, roles, info, series, fits, base, items, truth)


def review(rows, z, frame, roles, info, series, fits, base, items, truth):
    r, v, j, dt, extra, first = roles
    shot, hit, kill, death = (h[r, v] for h in truth)
    wait = series["wait"][r, v]
    chosen = info["loaded"][r, v]
    truthshot = shot <= 16
    for model in ("role", "available", "gated", "shift", "peer_all"):
        p = fits[model][:, 0]
        for cut in [0.25, 0.5, 0.7]:
            for name, mask in [("all", np.ones(len(r), bool)), ("distinct", first), ("one", None)]:
                alert = p >= cut
                if mask is None:
                    selected = np.flatnonzero(alert)
                    mask = np.zeros(len(r), bool)
                    mask[selected[np.unique(z["r"][r[selected]], return_index=True)[1]]] = True
                k = mask & alert
                if k.sum() < 10:
                    continue
                actual = truthshot[k]
                rows.append(
                    dict(
                        split="strict",
                        scope=name,
                        task="alert",
                        model=model,
                        cut=cut,
                        n=k.sum(),
                        rounds=len(np.unique(z["r"][r[k]])),
                        positive=actual.sum(),
                        miss=(~actual).sum(),
                        forecast=p[k].mean(),
                        observed=actual.mean(),
                        lead_median=np.median(shot[k & truthshot]) / 64,
                        death128=(death[k] <= 128).sum(),
                        hit64=(hit[k] <= 64).sum(),
                    )
                )
        bins = np.digitize(p, [0.05, 0.15, 0.3, 0.5, 0.7, 0.85])
        for b in range(7):
            m = bins == b
            if m.sum() < 5:
                continue
            rows.append(
                dict(
                    split="strict",
                    scope="all",
                    task="calibration",
                    model=model,
                    cut=b,
                    n=m.sum(),
                    forecast=p[m].mean(),
                    observed=truthshot[m].mean(),
                    positive=truthshot[m].sum(),
                )
            )
    q = fits["gated"][:, 0]
    old = fits["available"][:, 0]
    live = info["threat"][r, v]
    for name, mask in dict(
        fast=chosen & (wait > 1) & (wait <= 8),
        locked=chosen & (wait > 16),
        reload=info["reload"][r, v],
        utility=info["utility"][r, v],
        last=info["last"][r, v],
        spent=info["spent"][r, v],
    ).items():
        for actual in (True, False):
            ok = first & mask & (truthshot == actual)
            if not ok.any():
                continue
            ids = np.flatnonzero(ok)
            a = ids[np.argmax((q[ids] - old[ids]) * (1 if name == "fast" else -1) + 0.05 * live[ids])]
            b = r[a]
            u = v[a]
            entry = frame.iloc[b]
            print(
                "case",
                name,
                actual,
                entry.pair,
                entry["map"],
                entry["round"],
                "tick",
                z["tick"][b],
                "injured",
                z["tick"][b] - dt[a],
                "src",
                j[a],
                "v",
                u,
                "item",
                items[b, 1, u],
                items[b, 0, u],
                "ammo",
                series["mag"][b, u],
                "wait",
                wait[a],
                "p",
                round(old[a], 4),
                round(q[a], 4),
                "next",
                shot[a],
                hit[a],
                kill[a],
                death[a],
                "T",
                round(base[b], 4),
                int(z["win"][b]),
            )


if __name__ == "__main__":
    experiment(True)
