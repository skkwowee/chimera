"""Cross-team support, isolation and approach geometry at the preplant cutoff.

All distances are static directed nav approximations from pairpaths16 and
pressgrid16. A short detour via a player is a route opportunity and says
nothing about actual movement, vision or awareness. Keep only the roster
alive at the pause. Prior substitutes one-second-old poses and equipment.
Peer reassigns capability to a different living player within the side.
Away exchanges the two sites. Plain averages ability within a team.
Air uses Euclidean distance. No future combat or movement enters
the forecast.

Refit on each outer training sample with one Newton step from the current
state, economy and action model. Transfer log-odds changes at the pause
to Pine wait_half_full. Frozen development panels overlap. Compare the same
fixed predictions using uniform clocks and equal series, rounds and pauses.
Direct adds 35% of the fitted shift. Late adds the corresponding shift
from training after 30 seconds only. Phase applies half of late minus
all-clock shifts, only after 30 seconds. Full uses the strengths around
both sites, entered separately. Shrink subtracts 20% of the shift.
Joint keeps Pine resolution fixed, enforcing feasible winner bounds.
Schedules and corrections follow inspection of these same development
panels. Intervals ignore model selection and overlapping training sets.
Run --split on each panel then --score, or no arguments to fit and score.
"""

import argparse
import time

import numpy as np
import pandas as pd
from commitjoint16 import data
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from larchearly16 import LINK, WIN, joint
from marshearly16 import adjust, inputs, offsets
from order16 import weights
from passagegrid16 import read
from pineearly16 import read_pine
from scipy.special import expit
from tidetail16 import intervals


def path(s):
    return OUT / f"quayearly-{s}-local.npz"


def setup():
    z = inputs()
    g, t = data()
    r, x = read_pine()
    n = len(r)
    for u in (g, z):
        np.testing.assert_array_equal(u["r"], r)
    live = g["live"]
    carrier = g["carrier"]
    peer = np.where(live, g["peer"], np.arange(10))
    np.testing.assert_array_equal(np.sort(peer, 1), np.broadcast_to(np.arange(10), peer.shape))
    ix = np.arange(n)[:, None]
    pair = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r]
    inventory = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -3::2].astype("f")
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -3::2]
    with np.load(OUT / "pressgrid-local.npz") as f:
        dist = f["dist"][r][ix, np.c_[t["site"], 1 - t["site"]]][:, :, -2:]
        np.testing.assert_allclose(dist[:, :, -1, :, 0], g["route"])
    h = development()[1][r, -3::2]
    assert not (live & (h[:, 0, :, 5] <= 0)).any()
    np.testing.assert_array_equal(h[:, 1, :, 5] > 0, live)
    np.testing.assert_array_equal(inventory[:, 1, :, 0], carrier)
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    valid = live[:, None] & live[:, :, None]
    foe = valid & ~same
    ally = valid & same & ~np.eye(10, dtype=bool)
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)
    late = expit((g["clock"] - 55) / 13)
    urgency = np.exp(-z["left"] / 26)

    def sides(u):
        return (u * live).reshape(n, 2, 5).sum(2)

    def margin(u):
        return (u * live) @ sign

    def pack(*values):
        return np.column_stack([sides(v) for v in values])

    def contrast(*values):
        return np.column_stack([margin(v) for v in values])

    helmet = x[:, :, 1]
    gun = x[:, :, 2:9].sum(2)
    premium = x[:, :, 2:5].sum(2)
    supply = inventory[:, 1, :, 1:6].sum(2)
    m = z["markers"]
    base = np.c_[read()["base"], m["tempo"], m["cues"], pack(gun, premium, helmet, supply), margin(supply)]

    def snapshot(k=-1, wrong=False, air=False, rev=False, other=False, plain=False):
        p = pair[:, k, :, :, 0 if air else 3]
        if rev:
            p = p.swapaxes(1, 2)
        site = dist[:, :, k, :, int(air)]
        q = h[:, k]
        items = inventory[:, k]
        load = items[:, :, 1:6].sum(2) / 4
        money = (q[:, :, 7] / 5000).clip(0, 1)
        hp = q[:, :, 5] / 100
        active = hand[:, k]
        gunready = (active[:, :, 0] >= 4) & (active[:, :, 1] > 0) & (active[:, :, 2] == 0)
        value = (0.35 + 0.25 * np.sqrt(hp) + 0.15 * money + 0.15 * gunready + 0.10 * load) * live
        if wrong:
            value = value[ix, peer]
            load = load[ix, peer]
            gunready = gunready[ix, peer]
        if plain:
            value = np.repeat(sides(value) / sides(live), 5, axis=1) * live
            load = np.repeat(sides(load) / sides(live), 5, axis=1) * live
        c = carrier
        held = c.any(1)

        def holder(a):
            return (c * a).sum(1)

        # For each current location j, compare direct arrivals i -> j.
        influence = np.exp(-p / 725)
        friend = influence * ally
        threat = influence * foe
        own = friend.sum(1)
        enemy = threat.sum(1)
        nearest = friend.max(1)
        danger = threat.max(1)
        ratio = expit(4 * (danger - nearest)) * danger
        escape = threat.max(2)
        alone = (1 - nearest) * danger
        siege = (enemy - danger) * (1 - nearest)
        support = (friend * value[:, :, None]).sum(1)
        press = (threat * value[:, :, None]).sum(1)
        local = value + support - press
        # Shared enemy weighted by support arriving from the second player's position.
        # Discount double-counting a pair by retaining only maximal co-pressure.
        overlap = (threat.swapaxes(1, 2) @ threat) * ally
        common = overlap.max(1)
        links = contrast(nearest, danger, alone, siege, ratio, enemy * own, common, common * nearest, escape - danger)
        # Weight an isolated actor by what their absence might remove.
        roles = contrast(
            value * ratio,
            value * danger,
            load * alone,
            gunready * alone,
            value * common,
            gunready * danger,
            press * danger,
            support * danger,
            expit(-3 * local) * danger,
            expit(3 * local) * enemy,
        )
        # Which allies or opponents sit on a short detour from
        # the current carrier to a defender, in either direction?
        via = (p * c[:, :, None]).sum(1)
        back = (p * c[:, None, :]).sum(2)
        toward = np.maximum(via[:, :, None] + p - via[:, None, :], 0)
        defend = np.maximum(p + back[:, None, :] - back[:, :, None], 0)
        enemy_ct = live & (sign[None, :] < 0)
        guard = live & (sign[None, :] > 0) & ~c
        shield = np.exp(-toward / 400) * guard[:, :, None] * enemy_ct[:, None, :]
        block = np.exp(-defend / 400) * enemy_ct[:, :, None] * guard[:, None, :]
        cover = shield.max(1)
        front = block.max(2)
        exposed = np.exp(-back / 1000) * enemy_ct
        outnumbered = exposed * (1 - cover)
        escort = (
            held[:, None]
            * np.c_[
                holder(nearest),
                holder(danger),
                holder(own),
                holder(enemy),
                holder(ratio),
                holder(siege),
                holder(value),
                holder(support),
                holder(press),
                holder(load),
                exposed.sum(1),
                outnumbered.sum(1),
                outnumbered.max(1),
                (cover * exposed).sum(1),
                (front * exposed).sum(1),
                (exposed * value).sum(1),
                (outnumbered * gunready).sum(1),
                (shield * value[:, :, None] * exposed[:, None, :]).sum((1, 2)),
            ]
        )
        # Distinguish defenders inside the carrier's two approach corridors
        # from teammates already ahead with a similar route to that site.
        corridor = []
        for a in (0, 1):
            room = site[:, a]
            route = holder(room)
            detour = (via + room - route[:, None]).clip(min=0)
            access = np.exp(-detour / 500) * live * ~c
            ahead = expit((route[:, None] - room) / 250)
            danger = access * ahead
            direct = np.exp(-room / 900) * live
            share = expit((route[:, None] * 0.75 + 350 - room) / 260) * live
            corridor.append(
                np.c_[
                    pack(access, danger, share, danger * value),
                    contrast(
                        share * value,
                        danger * gunready,
                        danger * load,
                        direct * support,
                        direct * press,
                        direct * ratio,
                        share * local,
                    ),
                ]
            )
        main, off = corridor
        road = np.c_[main, main - off] * held[:, None]
        # Follow the nearest site separately from the opposite site.
        center = np.exp(-site[:, int(other)] / 900) * live
        far = np.exp(-site[:, int(not other)] / 900) * live

        def strength(v):
            return contrast(v * value, v * ratio, v * press, v * support, v * common, v * local, v * load)

        focus = strength(center)
        mass = contrast(center, center**2)
        off = strength(far)
        return dict(
            focus=focus,
            off=off,
            links=links,
            roles=roles,
            escort=escort,
            road=road,
            mass=mass,
            other_mass=contrast(far, far**2),
            both=focus + off,
            free=contrast(center * (1 - nearest), center * (1 - escape), center * value * (1 - escape)),
            claimed=contrast(center * value, center * load, center * hp, center * gunready),
            nearby=contrast(center * ratio, center * press, center * support, center * common),
        )

    current = snapshot()
    blocks = dict(base=base, **current)
    labels = ["links", "roles", "escort", "road", "focus"]
    small = np.c_[current["links"][:, 2:6], current["escort"][:, [0, 1, 4, 7, 8, 11]], current["focus"]]
    blocks.update(
        late=small * late[:, None],
        urgency=small * urgency[:, None],
        time_focus=current["focus"] * late[:, None],
        time_mass=current["mass"] * late[:, None],
    )
    raw = np.column_stack(list(blocks.values())).astype("f")
    assert np.isfinite(raw).all()
    j = 0
    col = {}
    for name, u in blocks.items():
        col[name] = np.arange(j, j + u.shape[1])
        j += u.shape[1]
    shared = col["base"]
    scope = {k: np.r_[shared, q] for k, q in col.items() if k != "base"}
    for name, keys in dict(
        terrain=labels,
        full=["focus", "off"],
        squad=labels[:2],
        carrier=labels[2:4],
        pressure=["roles", "focus"],
        space=["links", "focus"],
        safety=["escort", "links"],
        sides=["road", "focus"],
        phase=["late", "urgency"],
    ).items():
        scope[name] = np.concatenate([shared] + [col[k] for k in keys])
    np.testing.assert_array_equal(scope["full"], np.arange(len(scope["full"])))
    scope["risk"] = np.r_[shared, col["links"][2:6]]
    scope["proximity"] = np.r_[shared, col["escort"][:6]]
    scope["backline"] = np.r_[shared, col["escort"][6:]]
    scope["main"] = np.r_[shared, col["road"][:15]]
    scope["single"] = np.r_[shared, col["mass"][0]]
    scope["strength"] = np.r_[shared, col["focus"][0]]
    scope["advantage"] = np.r_[shared, col["focus"][5]]
    scope["reserve"] = np.r_[shared, col["focus"][6]]
    scope["numbers"] = np.r_[shared, col["mass"], col["other_mass"]]
    for k, m in dict(stock=[6], strength_pair=[0], exposure=[1, 2, 3, 4, 5], light=[0, 6]).items():
        scope[k] = np.r_[shared, col["focus"][m], col["off"][m]]

    def replace(**kwargs):
        x = snapshot(**kwargs)
        return np.r_[col["focus"], col["off"]], np.c_[x["focus"], x["off"]].astype("f")

    controls = dict(
        peer=replace(wrong=True),
        prior=replace(k=0),
        away=replace(other=True),
        air=replace(air=True),
        reverse=replace(rev=True),
        plain=replace(plain=True),
    )
    return z, raw, shared, scope, controls


def fit(parts, split):
    z, raw, shared, scope, swaps = parts
    start = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        tr, te = f[split + "_train"], f[split + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    names = z["frame"].series.to_numpy()
    clock = z["frame"].seconds.to_numpy()
    masks = [z["r"] >= 0, clock > 30, clock > 50]
    bank = {k: np.full((use.sum(), len(masks)), np.nan) for k in [*scope, *swaps]}
    for n, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(names[a]) & set(names[b])
        train = raw[a]
        loc = train.mean(0)
        sd = train.std(0).clip(0.08)
        x = ((raw - loc) / sd).clip(-5, 5).astype("f")
        control = {k: (i, ((v[b] - loc[i]) / sd[i]).clip(-5, 5)) for k, (i, v) in swaps.items()}
        for j, m in enumerate(masks):
            shift = offsets(x, z["y"], a & m, b, shared, scope, control)
            for k, v in shift.items():
                bank[k][b[use], j] = v
        if n % 20 == 0:
            print(split, n, round(time.perf_counter() - start, 2), flush=True)
    assert all(np.isfinite(v).all() for v in bank.values())
    np.savez(path(split), r=z["r"][use], **bank)
    print(split, round(time.perf_counter() - start, 2), flush=True)


def evaluate(s, policy, r, bank, clock):
    with np.load(OUT / f"pinescore-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        past = f["wait_half_full"]
    flow = past @ LINK
    ref = past @ WIN
    live = past[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
    pred = {"pine": ref}
    for k, v in bank.items():
        pred["direct_" + k] = adjust(ref, 0.35 * v[:, 0])
        pred["late_" + k] = adjust(ref, 0.35 * v[:, 1] * (clock > 30))
        pred["phase_" + k] = adjust(ref, 0.5 * (v[:, 1] - v[:, 0]) * (clock > 30))
        pred["shrink_" + k] = adjust(ref, -0.2 * v[:, 0])
        if k in ("full", "mass", "numbers", "focus", "off", "both", "away", "prior", "peer", "plain", "reverse"):
            pred["last_" + k] = adjust(ref, 0.5 * (v[:, 2] - v[:, 0]) * (clock > 50))
            pred["smooth_" + k] = adjust(ref, 0.5 * (v[:, 1] - v[:, 0]) * np.clip((clock - 10) / 40, 0, 1))
    out = {}
    for name in (
        "phase_full",
        "phase_focus",
        "phase_prior",
        "phase_peer",
        "phase_plain",
        "phase_away",
        "phase_numbers",
        "phase_stock",
        "phase_light",
        "shrink_both",
        "shrink_focus",
    ):
        val = joint(flow, live, pred[name])
        pred["joint_" + name] = val @ WIN
        out[name] = val
    np.savez(OUT / f"quayearly-{s}-{policy}-local.npz", r=r, pine=past, **out)
    return pred


def report():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            bank = dict(f)
        r = bank.pop("r")
        frame = d.iloc[r].reset_index(drop=True)
        seconds = frame.seconds.to_numpy()
        y = frame.win.to_numpy(int)
        for policy in ("clock", "review"):
            pred = evaluate(split, policy, r, bank, seconds)
            primary = [
                "pine",
                "phase_full",
                "phase_peer",
                "phase_prior",
                "phase_plain",
                "phase_away",
                "phase_numbers",
                "phase_focus",
                "phase_off",
                "shrink_both",
                "shrink_focus",
                "joint_phase_full",
                "direct_full",
                "joint_phase_numbers",
                "joint_shrink_both",
                "joint_shrink_focus",
                "late_full",
            ]
            for scope, sel in [
                ("all", r >= 0),
                ("early", seconds <= 30),
                ("later", seconds > 30),
                ("last", seconds > 50),
            ]:
                sub = frame.iloc[sel]
                mode = "review" if policy == "review" else "clock"
                w = weights(sub) if mode == "review" else np.ones(len(sub)) / len(sub)
                names = list(pred) if scope == "all" else primary
                losses = {k: np.square(pred[k][sel] - y[sel]) for k in names}
                pairs = [("pine", k) for k in names if k != "pine"]
                pairs.extend(
                    [
                        ("phase_" + k, "phase_full")
                        for k in ("peer", "prior", "plain", "away", "numbers", "focus", "off")
                    ]
                )
                if scope == "all":
                    pairs.extend(
                        [
                            ("joint_phase_" + k, "joint_phase_full")
                            for k in ("prior", "peer", "plain", "numbers", "light")
                        ]
                    )
                    pairs.extend([("phase_" + k, "phase_full") for k in ("air", "reverse", "light", "stock", "both")])
                base = np.column_stack([losses[a] for a, b in pairs])
                new = np.column_stack([losses[b] for a, b in pairs])
                stats = intervals(sub, w, base - new)
                stats.update(base=w @ base, score=w @ new, gain=w @ (base - new))
                if scope == "all":
                    e = intervals(sub.assign(series=sub.event), w, base - new)
                    stats.update(event_low=e["series_low"], event_high=e["series_high"])
                for i, (a, b) in enumerate(pairs):
                    rows.append(
                        dict(
                            split=split,
                            policy=policy,
                            scope=scope,
                            ref=a,
                            model=b,
                            n=len(sub),
                            **{k: v[i] for k, v in stats.items()},
                            before=w @ pred[a][sel],
                            after=w @ pred[b][sel],
                            observed=w @ y[sel],
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "quayearly.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='pine' and model=='joint_phase_full'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split or not args.score:
        z = setup()
        if args.split:
            fit(z, args.split)
            return
        for split in SPLITS:
            fit(z, split)
    report()


if __name__ == "__main__":
    main()
