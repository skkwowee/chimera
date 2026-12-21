"""Juniper. Development-only inventory reconciliation and T-win scenarios.

Run with --extract 0 and --extract 1 for the event audit then without
arguments for all panels. Audit uses 22 of 83 demos, two in every eight
in sorted series/demo order. Event contrasts revert to their reference
outside this panel. Use only observations after two seconds past freeze
end through the current cutoff, including grenade weapon_fire, pickups
and parser-reported purchases. A purchase flag does not prove a genuine
buy. Donor is an inferred drop by another teammate in the interval,
based on HE start + pickups - throws - end. No item identity linkage.
HE audit masks can overlap. Gun-only inventory rises track AK, AWP and
M4 variants, and primary includes all Pine long weapons.

All-panel Exchange uses each player's sampled inventory at half-second
intervals after +2s. For missing intervals use a net change. Count live
primary holders who added any of the four rifles or five types of grenade
at least once. Subtract .03 times T minus CT count, scaled by 4p(1-p)
from Narrow and clip as in Lindenblend. Wrong rotates inventory history
among living teammates. Paired requires simultaneous same-side depletion
of the same item. Mix also subtracts .025 times the T minus CT minimum
initial grenade count among survivors if the cheaper side started with
10,000 to under 15,000 of equipment. Wide disables Exchange if either
side started below 10,000. These are association tests, no causal claim.
First10 masks only evaluate at 10 seconds, and Start10 uses observations
through +10 at later clocks. Current and earlier inventories are observed
snapshots, so intermediate changes and true pickups may be missed.

Positive gain reduces T-win Brier. Clock weights pauses equally and Review
balances series then rounds then pauses. More than 6000 candidate feature
and mask combinations were explored in development. Refits of the parent
models overlap. Series intervals hold forecasts fixed and do not account
for search or training uncertainty."""

import argparse

import numpy as np
import pandas as pd
from birchflow16 import load
from history16 import OUT
from islegrid16 import SPLITS
from larchearly16 import LINK
from lindenflow16 import prepare
from objectives15 import DemoParser, sources
from order16 import weights
from tarnearly16 import compare
from zephyrflow16 import calibrate


def extract(z, part):
    src = {k: p for p, k in sources()}
    d = z["h"]
    items = [
        "smokegrenade",
        "flashbang",
        "hegrenade",
        "molotov",
        "incgrenade",
        "ak47",
        "m4a1_silencer",
        "m4a1",
        "awp",
        "galilar",
        "famas",
        "mac10",
        "mp9",
    ]
    purchases = [
        "Smoke Grenade",
        "Flashbang",
        "High Explosive Grenade",
        "Molotov",
        "Incendiary Grenade",
        "AK-47",
        "M4A1-S",
        "M4A4",
        "AWP",
        "Galil AR",
        "FAMAS",
        "MAC-10",
        "MP9",
    ]
    count = np.zeros((len(d), 3, 10, len(items)), np.int16)
    recent = np.zeros_like(count)
    observed = np.zeros(len(d), bool)
    for m, ((series, demo), idx) in enumerate(d.groupby(["series", "demo"]).indices.items()):
        if m % 8 != part:
            continue
        observed[idx] = True
        data = d.iloc[idx]
        p = DemoParser(str(src[f"{series}/{demo}"]))
        start = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"][:, 0].astype(int)
        events = dict(p.parse_events(["item_pickup", "item_purchase", "weapon_fire"]))
        who = p.parse_ticks(["team_num", "health"], ticks=np.unique(start).tolist())
        who = who[who.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        all_events = []
        events["weapon_fire"]["weapon"] = events["weapon_fire"]["weapon"].str.removeprefix("weapon_")
        for a, (e, uid, name, names) in enumerate(
            [
                ("item_pickup", "user_steamid", "item", items),
                ("item_purchase", "steamid", "item_name", purchases),
                ("weapon_fire", "user_steamid", "weapon", items[:5]),
            ]
        ):
            ev = events[e].dropna(subset=[uid])

            for t, u, g in ev.loc[ev[name].isin(names), ["tick", uid, name]].itertuples(index=False, name=None):
                all_events.append((t, int(u), a, names.index(g)))
        for k, q in data.groupby("round").indices.items():
            ix = idx[q]
            s = start[k - 1]
            roster = who.loc[s]
            slots = {
                int(v): a
                for a, v in enumerate(
                    [
                        i
                        for team in (2, 3)
                        for i in sorted(roster.index[(roster.team_num == team) & (roster.health > 0)])
                    ]
                )
            }
            assert len(slots) == 10
            now = s + d.seconds.to_numpy()[ix] * 64
            end = now.max()
            for t, u, a, g in all_events:
                if s + 128 < t <= end and u in slots:
                    count[ix[now >= t], a, slots[u], g] += 1
                    recent[ix[(now >= t) & (now < t + 320)], a, slots[u], g] += 1
        if m % 10 == part:
            print(m, flush=True)
    np.savez(OUT / f"juniperflow-events{part}-local.npz", r=z["r"], count=count, recent=recent, observed=observed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=int, choices=[0, 1])
    a = parser.parse_args()
    z = prepare()
    if a.extract is not None:
        extract(z, a.extract)
        return
    analyze(z)


def observed(z):
    parts = [load(f"juniperflow-events{i}", z["r"], "count", "recent") for i in range(2)]
    return tuple(a + b for a, b in zip(*parts, strict=True))


def events(z):
    d = z["h"]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[z["r"], :, :, 1:10].astype("i2")
    n = len(d)
    diff = np.diff(inv, axis=1)
    incoming = diff.clip(0)
    outgoing = (-diff).clip(0)
    group = outgoing.reshape(n, 16, 2, 5, 9).sum(3).repeat(5, axis=2)
    paired = incoming * (group > 0)
    counts = np.stack([incoming, paired, outgoing], axis=2)
    recent = counts[:, -10:].sum(1)
    hist = np.empty_like(recent)
    age = z["time"]
    start = z["freeze"][:, :, 7:16]
    # Earlier clocks are only used chronologically.
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        ix = ix[np.argsort(age[ix])]
        first = ix[0]
        gap = inv[first, 0] - start[first]
        increments = recent[ix].copy()
        for j in np.flatnonzero(np.diff(age[ix]) != 5) + 1:
            delta = inv[ix[j], -1] - inv[ix[j - 1], -1]
            increments[j] = 0
            increments[j, 0] = delta.clip(0)
            increments[j, 2] = (-delta).clip(0)
        hist[ix] = increments.cumsum(0) + counts[first, :6].sum(0)
        hist[ix, 0] += gap.clip(0).astype(int)
        hist[ix, 2] += (-gap).clip(0).astype(int)
    np.testing.assert_array_equal(hist[:, 2] - hist[:, 0], start - inv[:, -1])
    return hist, recent


def side(v):
    return v.reshape(len(v), 2, 5).sum(2)


def margin(v):
    a = side(v)
    return a[:, 0] - a[:, 1]


def least(v):
    a = v.reshape(len(v), 2, 5).min(2)
    return a[:, 0] - a[:, 1]


def link(z):
    n = len(z["r"])
    live = z["live"]
    hp = z["hp"]
    low = side(z["start"]).min(1) < 2
    full = z["count"].min(1) == 5
    primary = z["inv"][:, :, 2:9].sum(2)
    light = (0.025 * low * margin(hp * primary)).clip(0)
    curr = z["stock"][:, :, 1:6].astype(float)
    init = z["freeze"][:, :, 7:12].astype(float)
    he = init[:, :, 2] - curr[:, :, 2]
    term = 0.035 * full * least(he)
    return n, live, hp, low, full, primary, light, curr, init, he, term


def changes(z):
    n, live, hp, low, full, primary, light, curr, init, he, term = link(z)
    count, recent = events(z)
    obs, rec = observed(z)
    ok = sum(load(f"juniperflow-events{i}", z["r"], "observed")[0].astype(int) for i in range(2)) > 0
    pickup = obs[:, 0, :, 2]
    purchase = obs[:, 1, :, 2]
    throw = obs[:, 2, :, 2]
    late = rec[:, 2, :, 2]
    buy = purchase > 0
    gain = he < 0
    drops = he + pickup - throw
    other = np.repeat(side(drops > 0), 5, axis=1) - (drops > 0)
    received = (pickup > 0) & ~buy
    peer = z["peer"]
    row = np.arange(n)[:, None]
    part = gain & received & (other > 0)
    new = gain & received & (other == 0)
    omitted = gain & (pickup == 0) & ~buy
    positive = he.clip(min=0)
    hemin = least(he)
    arms = count[:, 0, :, 5:].sum(2) > 0

    def move(v):
        return light + 0.035 * full * least(v.astype(float))

    terms = dict(
        check=light + term,
        only_spent=move(positive),
        only_gain=move(he.clip(max=0)),
        from_pickup=move(positive - (gain & received)),
        from_teammate=move(positive - part),
        from_ground=move(positive - new),
        verify=move(throw - received),
        receiver=move(positive - (gain & received[row, peer])),
        actual=move(throw),
        recent=move(late),
        earlier=move(throw - late),
        depletion=move(throw.clip(0, 1)),
        availability=move(-curr[:, :, 2]),
        start=move(init[:, :, 2]),
        team=light + 0.035 * full * margin(he) / 5,
        team_throw=light + 0.035 * full * margin(throw) / 5,
        matched=move(positive - (gain & (count[:, 1, :, 2] > 0))),
        intact=term + (0.025 * low * margin(primary * hp * (~arms))).clip(0),
        wrong_gun=term + (0.025 * low * margin(primary[row, peer] * hp)).clip(0),
        older_gun=term + (0.025 * low * margin(primary * hp * (recent[:, 0, :, 5:].sum(2) == 0))).clip(0),
        no_transfer=term + light * (~arms.any(1)),
    )
    for key in (
        "from_pickup",
        "from_teammate",
        "from_ground",
        "verify",
        "receiver",
        "actual",
        "recent",
        "earlier",
        "depletion",
        "team_throw",
    ):
        terms[key] = np.where(ok, terms[key], terms["check"])
    active = full & (hemin != 0)
    masks = dict(
        audit=active & ok,
        audit_gain=active & ok & gain.any(1),
        he=active,
        he_gain=active & gain.any(1),
        he_use=active & ok & (least(positive) != 0),
        he_full_throw=active & (least(throw) != 0),
        he_buy=active & (gain & buy).any(1),
        he_receiver=active & (gain & received).any(1),
        he_donor=active & part.any(1),
        he_ground=active & new.any(1),
        he_missing=active & ok & omitted.any(1),
        guns=light > 0,
        gun_pick=(light > 0) & arms.any(1),
        gun_none=(light > 0) & ~arms.any(1),
        opening=z["time"] == 10,
    )
    for tag, mask in masks.items():
        h = z["h"].iloc[mask]
        print(tag, len(h), len(h[["series", "demo", "round"]].drop_duplicates()), h.series.nunique())
    picked = count[:, 0].sum(2) > 0
    utility = count[:, 0, :, :5].sum(2) > 0
    audited = obs[:, 0, :, :5].sum(2) > 0
    first_pick = np.zeros_like(picked)
    for ix in z["h"].groupby(["series", "demo", "round"]).indices.values():
        j = ix[np.argmin(z["time"][ix])]
        if z["time"][j] == 10:
            first_pick[ix] = picked[j]
    before = (count[:, 0] - recent[:, 0]).sum(2) > 0
    cheap = (side(z["start"]).min(1) >= 2) & (side(z["start"]).min(1) < 3)
    paired = count[:, 1].sum(2) > 0
    exchange = -0.03 * margin(picked * primary)
    overlay = dict(
        exchange=exchange,
        all_live=-0.03 * margin(picked * live),
        all_slots=-0.03 * margin(picked),
        utility=-0.03 * margin(utility * live),
        guns_only=-0.03 * margin(arms * live),
        wrong=-0.03 * margin(picked[row, peer] * primary),
        previous=-0.03 * margin(before * primary),
        last=-0.03 * margin((recent[:, 0].sum(2) > 0) * primary),
        complete=exchange * full,
        damaged=exchange * ~full,
        paired=-0.03 * margin(paired * primary),
        held=-0.03 * margin((curr.sum(2) > 0) * primary),
        audit_pick=-0.03 * ok * margin(audited * live),
        audit_inventory=-0.03 * ok * margin(utility * live),
        half=exchange * 0.5,
        mix=exchange - 0.025 * cheap * least(np.where(live, init.sum(2), 30)),
    )
    purchased = obs[:, 1, :, :5].sum(2) > 0
    mask10 = z["time"] == 10
    extra = -0.025 * cheap * least(np.where(live, init.sum(2), 30))
    overlay.update(
        audit_buy=-0.03 * ok * margin(purchased * live),
        audit_free=-0.03 * ok * margin((audited & ~purchased) * live),
        start10=-0.03 * margin(first_pick * primary),
        after10=-0.03 * margin((picked & ~first_pick) * primary),
        mix_band=extra,
        mix_peer=overlay["wrong"] + extra,
        wide=exchange * (~low) + extra,
        late_band=overlay["previous"] + extra,
        skip_weak=exchange * (~low),
        initial_band=-0.03 * margin(first_pick * primary) + extra,
    )
    masks.update(
        event_buy=ok & purchased.any(1),
        audited_no_buy=ok & ~purchased.any(1),
        first10=mask10 & first_pick.any(1),
        sample=ok,
        any_pick=picked.any(1),
        full=full,
        partial=~full,
        paired=paired.any(1),
        buy_band=cheap,
    )
    return terms, overlay, masks


def trial(z, s, terms, overlay, masks, rows):
    ix = np.flatnonzero(z["flags"][s][1].any(0))
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    for policy in ("clock", "review"):
        (narrow, online, budget, gun, grenade) = load(
            f"lindenblend-{s}-{policy}", r, "narrow", "online", "budget", "gun", "grenade"
        )
        (prior,) = load(f"yarnflow-{s}-{policy}", r, "relay_none")
        mass = prior @ LINK

        def clip(p, mass=mass):
            return p.clip(mass[:, 3], 1 - mass[:, 2])

        scores = {k: clip(budget + clip(online + 4 * online * (1 - online) * v[ix]) - online) for k, v in terms.items()}
        np.testing.assert_allclose(scores.pop("check"), narrow, atol=3e-7)
        scores.update(narrow=narrow, online=online, budget=budget, gun=gun, grenade=grenade)
        scores.update({k: clip(narrow + 4 * narrow * (1 - narrow) * v[ix]) for k, v in overlay.items()})
        np.savez(OUT / f"juniperflow-{s}-{policy}-local.npz", r=r, **scores)
        bank = {k: dict(win=(v - y) ** 2) for k, v in scores.items()}
        tests = [("narrow", k) for k in scores if k != "narrow"]
        tests.extend([("gun", "narrow"), ("grenade", "narrow")])
        w = weights(h) if policy == "review" else np.full(len(y), 1 / len(y))
        stats = {k: calibrate(y, v, w) for k, v in scores.items()}
        first = len(rows)
        compare(rows, s, policy, "all", h, bank, tests, r >= 0)
        for row in rows[first:]:
            row.update(stats[row["model"]])
            row.update({"ref_" + k: v for k, v in stats[row["ref"]].items()})
        if s == "strict" and policy == "review":
            for name, sel in masks.items():
                sub = sel[ix]
                if h.series[sub].nunique() < 2:
                    continue
                start = len(rows)
                compare(
                    rows,
                    s,
                    policy,
                    name,
                    h,
                    bank,
                    [
                        ("narrow", "exchange"),
                        ("narrow", "mix"),
                        ("narrow", "wide"),
                        ("gun", "narrow"),
                        ("grenade", "narrow"),
                    ],
                    sub,
                )
                for row in rows[start:]:
                    row["rounds"] = len(h.loc[sub, ["series", "demo", "round"]].drop_duplicates())


def analyze(z):
    rows = []
    terms, overlay, masks = changes(z)
    for s in SPLITS:
        trial(z, s, terms, overlay, masks, rows)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "juniperflow.csv", index=False, float_format="%.10f")
    print(
        f.query("scope == 'all' and model == 'exchange'")[
            ["split", "policy", "base", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
