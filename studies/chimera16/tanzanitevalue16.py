"""Tanzanite. Price live inventory vs cash and material at the first wound read.

Fixed primary: full field inventory plus exposure-weighted active guns
versus Spodumene Direct on the first eligible wound decision per round,
strict development. Retain the same decisions for all models. Forecast
the side of the wounded player to win. Use all eligible observations
for fitting. No held forecasts enter refitting. Series bootstrap holds
predictions fixed. First breaks simultaneous ties by original row.
Refit strict excluding tournament, map and teams, clean also excluding
shared players. Maps and teams are overlapping development sensitivities.

Read inventories, defuse kits, helmets, ammo and weapon timers directly
from replays at freeze end and exactly 128 ticks after the initial gun
wound. Cross-check living slots against independent replays of HP and
ammunition. Only surviving slots count. Freeze uses starting inventories
of those same survivors, not a forecast made before combat. Money is
equipment value on the person, not account balance. The kit and bomb
roles are observed. Enemy exposure uses spectator estimates including
wall, smoke, flash, facing and gear. Timer readiness is an approximation
and does not account for future switches. A carried primary may be
holstered. An apparently unheld bomb can be in transition.

Field adds actual held primary classes, grenades and helmets to a common
objective block with C4, zone and kit status. Full adds loaded weapons
and exposure interactions. Swap cycles nonobjective equipment among
living teammates while leaving current HP, location, objectives and
the base price fixed. No intent, perception or causal inference.
"""

import numpy as np
import pandas as pd
from clinozoisitearm16 import FAMILY
from gapfresh16 import rotate
from scipy.special import expit
from spodumenevalue16 import OUT, SPLIT, bank, boot, v
from zoisitekit16 import COLS, DemoParser, sources
from zones16 import ZONE


def equipment(z, x):
    d = z["d"]
    a = x["a"]
    ids, ix = np.unique(a, return_inverse=True)
    r = z["r"][ids]
    t = z["t"]
    order = t["order"][ids]
    clock = t["clock"][ids] + 128
    with np.load(OUT / "refugegrid-local.npz") as f:
        start = f["start"][t["e"][ids]]
        cur = f["x"][t["e"][ids], f["off"].searchsorted(128)]
    groups = d.iloc[r].groupby((d.series.astype(str) + "/" + d.demo).to_numpy()[r]).indices
    jobs = {k: p for p, k in sources() if k in groups}
    assert len(jobs) == len(groups)
    # Collapse observed items into presence indicators.
    items = [
        {"awp"},
        {"ak-47"},
        {"m4a4", "m4a1-s"},
        {"aug", "famas", "galil ar", "sg 553", "ssg 08"},
        {"smoke grenade"},
        {"flashbang"},
        {"high explosive grenade", "incendiary grenade", "molotov"},
        {"c4 explosive", "c4"},
    ]
    cols = [*COLS, "has_defuser", "has_helmet", ZONE]
    out = np.zeros((len(ids), 2, 10, len(cols) + len(items) + 4))
    for k, (key, idx) in enumerate(groups.items()):
        sample = np.r_[start[idx], clock[idx]]
        raw = DemoParser(str(jobs[key])).parse_ticks(
            ["team_num", "inventory", "active_weapon_name", *cols], ticks=np.unique(sample).tolist()
        )
        table = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        data = table[cols].to_numpy(dtype=float, na_value=0)
        packs = [set(str(i).lower() for i in g) if isinstance(g, list) else set() for g in table.inventory]
        held = np.array([[bool(inventory & group) for group in items] for inventory in packs])
        active = table.active_weapon_name.fillna("").str.lower().to_numpy()
        long = np.isin(active, sum(FAMILY[:5], ()) + ("sg 553",))
        pistol = np.isin(active, FAMILY[5] + FAMILY[6])
        smg = np.isin(active, FAMILY[7] + ("p90", "ump-45", "pp-bizon"))
        c4 = np.isin(active, ["c4", "c4 explosive"])
        matrix = pd.DataFrame(np.c_[data, held, long, pistol, smg, c4], index=table.index)
        for s in np.unique(start[idx]):
            roster = table.loc[s]
            names = [
                i for team in (2, 3) for i in sorted(roster.index[(roster.team_num == team) & (roster.health > 0)])
            ]
            assert len(names) == 10
            u = idx[start[idx] == s]
            q = (
                matrix.reindex(pd.MultiIndex.from_product([np.r_[s, clock[u]], names]))
                .fillna(0)
                .to_numpy()
                .reshape(-1, 10, out.shape[-1])
            )
            out[u, 0] = q[0]
            out[u, 1] = q[1:]
        live = cur[idx, :, 5] > 0
        for field, check in [(10, 5), (8, 8)]:
            np.testing.assert_array_equal(out[idx, 1, :, field][live], cur[idx, :, check][live])
        if k % 20 == 0:
            print("parsed", k + 1, len(jobs), flush=True)
    assert len(cols) == 16 and out.shape[-1] == 28
    values = out[np.arange(len(ids))[:, None, None], np.arange(2)[None, :, None], order[:, None, :]]
    return values[ix], cur[np.arange(len(ids))[:, None], order][ix]


def setup():
    z, x = bank()
    cache = OUT / "tanzanitevalue-derived-local.npz"
    checks = {k: x[k] for k in ("r", "tick", "who", "hp")}
    if cache.exists():
        with np.load(cache) as f:
            for k, arr in checks.items():
                np.testing.assert_array_equal(f[k], arr)
            x.update(
                blocks={k: f[k] for k in ("objective", "freeze", "field", "swap", "combat")},
                changed=f["changed"],
                long=f["long"],
                delta=f["delta"],
            )
        return z, x
    data, pos = equipment(z, x)
    n = len(x["r"])
    row = np.arange(n)
    live = pos[:, :, 5] > 0
    opponent = x["rival"]
    own = live & ~opponent
    assert np.array_equal(x["hp"], pos[row, x["j"], 5] / 100)
    current = data[:, 1]
    clock = z["clock"][x["a"]] + 2
    tside = x["who"] < 5
    sign = tside * 2.0 - 1
    exposure = x["pack"]["full"][:, :, 5] * opponent
    # For every player use proximity to the focal fight and current firing pressure.
    close = np.exp(-np.linalg.norm(pos[:, :, :3] - pos[row, x["j"], None, :3], axis=2) / 650)

    flash = pos[:, :, 14] > 0
    hp = pos[:, :, 5] / 100

    value = pos[:, :, 7] / 4500

    def net(arr):
        return ((own.astype(float) - opponent.astype(float)) * arr).sum(1)

    def status():
        kit = (current[:, :, 13] > 0) & live
        inside = (current[:, :, 15] > 0) & live
        carrier = (current[:, :, 23] > 0) & live
        drew = (current[:, :, 27] > 0) & live
        planted = x["basic"][:, 3] > 0
        late = np.exp(-np.maximum(115 - clock, 0) / 20)
        missing = ~carrier.any(1) & ~planted
        arm = inside & carrier
        return np.c_[
            sign * missing,
            sign * missing * late,
            sign * arm.any(1),
            sign * drew.any(1),
            sign * (arm & drew).any(1),
            sign * kit.any(1),
            sign * kit.any(1) * planted,
            net(inside),
            net(kit),
            net((1 - hp) * carrier),
        ]

    def inventory(f):
        awp, ak, m4, small, smoke, flashbang, other = f[:, :, 16:23].transpose(2, 0, 1)
        strong = awp + ak + m4 + small
        helmet = f[:, :, 14]
        counts = np.c_[
            net(awp),
            net(ak),
            net(m4),
            net(small),
            net(smoke),
            net(flashbang),
            net(other),
            net(helmet),
            net(strong) / live.sum(1),
            ((own * strong).sum(1) == 0) * 1.0 - ((opponent * strong).sum(1) == 0),
        ]
        return counts

    def combat(f):
        long, pistol, smg = f[:, :, 24:27].transpose(2, 0, 1)
        loaded = (long + pistol + smg) * (f[:, :, 8] > 0) * (f[:, :, 9] == 0)
        delay = np.maximum(f[:, :, 3] / 2 - f[:, :, 0] * 64, (f[:, :, 4] - f[:, :, 0]) * 64).clip(0, 96)
        ready = loaded * np.exp(-delay / 20) * (~flash)
        strong = f[:, :, 16:20].sum(2)
        focus = close + exposure
        return np.c_[
            net(long),
            net(pistol),
            net(smg),
            net(loaded),
            net(ready),
            net(long * ready),
            net(loaded * (f[:, :, 8] <= 3)),
            net(strong * hp),
            net(strong * focus),
            net(ready * long * focus),
            net(ready * hp),
            net(focus * (1 - ready) * value),
        ]

    peer = np.where(live, rotate(live), np.arange(10))
    wrong = current[row[:, None], peer]
    q = inventory(current)
    freeze = inventory(data[:, 0])
    active_long = live & (current[:, :, 24] > 0)
    roles = status()
    x.update(
        blocks=dict(objective=roles, field=q, freeze=freeze, combat=combat(current), swap=combat(wrong)),
        changed=(q != freeze).any(1),
        long=active_long.sum(1),
        delta=q - freeze,
    )
    np.savez_compressed(cache, **checks, **x["blocks"], changed=x["changed"], long=x["long"], delta=x["delta"])
    print(
        "live, drawn long, held long, different inventories",
        live.sum(),
        active_long.sum(),
        (current[:, :, 16:20].sum(2) * live).sum(),
        x["changed"].sum(),
        flush=True,
    )
    return z, x


def run(z, x, s):
    out = {}
    y = x["target"]["win"]
    a = x["a"]
    assigned = np.zeros(len(a))
    for tr, te in zip(*v.splits(z["d"], z["t"], s), strict=True):
        u, w = tr[a], te[a]
        assigned[w] += 1
        assert not (u & w).any()
        before = np.c_[
            v.intercept(v.design(x["raw"], u)),
            0.6 * v.design(x["primary"], u),
            0.6 * v.design(x["support"]["preempt"], u),
        ]
        direct = np.c_[before, 0.5 * v.design(x["extras"], u)]
        blocks = {k: 0.45 * v.design(f, u) for k, f in x["blocks"].items()}
        objective = np.c_[direct, blocks["objective"]]
        field = np.c_[objective, blocks["field"]]
        full = np.c_[field, blocks["combat"]]
        choices = dict(
            direct=direct,
            level=np.c_[before, 0.5 * v.design(x["variants"]["level"], u)],
            objective=objective,
            field=field,
            freeze=np.c_[objective, blocks["freeze"]],
            swap=np.c_[field, blocks["swap"]],
            full=full,
        )
        for key, mat in choices.items():
            beta = v.fit(mat[u], y[u], 125)
            out.setdefault(key, np.zeros(len(a)))[w] = expit(mat[w] @ beta)
    assert (assigned == 1).all()
    return out


def main():
    z, x = setup()
    y = x["target"]["win"]
    ix = np.arange(len(y))
    groups = dict(
        first=v.first(x["r"], x["tick"], -ix),
        all=ix,
        changed=ix[x["changed"]],
        balanced=ix[x["samecount"]],
        late=ix[z["clock"][x["a"]] >= 65],
    )
    rows = []
    for s in SPLIT:
        pred = run(z, x, s)
        for name, i in groups.items():
            if s != "strict" and name not in ("first", "all"):
                continue
            stat = boot(x, i)
            for ref, key in [
                ("direct", "full"),
                ("level", "full"),
                ("direct", "objective"),
                ("objective", "field"),
                ("freeze", "field"),
                ("field", "full"),
                ("swap", "full"),
            ]:
                p, q = pred[key][i], pred[ref][i]
                e = (p - y[i]) ** 2
                base = (q - y[i]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        model=key,
                        ref=ref,
                        n=len(i),
                        rounds=np.unique(x["r"][i]).size,
                        brier=e.mean(),
                        base=base.mean(),
                        obs=y[i].mean(),
                        mean=p.mean(),
                        **stat(base - e),
                    )
                )
        print(s, [round(float(o["gain"]), 6) for o in rows if o["split"] == s and o["scope"] == "first"], flush=True)
        if s == "strict":
            first = groups["first"]
            for key, ref in [("full", "direct"), ("field", "freeze")]:
                i = first[abs(pred[key] - pred[ref])[first].argmax()]
                print(
                    "case",
                    x["d"].iloc[x["r"][i]][["series", "demo", "round"]].to_dict(),
                    x["tick"][i],
                    x["who"][i],
                    x["long"][i],
                    x["delta"][i],
                    y[i],
                    {k: round(float(p[i]), 3) for k, p in pred.items()},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "tanzanitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
