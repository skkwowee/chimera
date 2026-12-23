"""Fornacite. Does pressure around the last C4 carrier improve round odds?

Development spectator study on Carminite's 1,584 post-kill misses. Each
has a living teammate and an opening from a rival. Price shooter-side
round victory from 6,936 broader misses before fold exclusions. At the
narrow clocks integrate prices over Mimetite Light's four joint shooter
and rival survival states through 64 ticks or round end. Remove forecast
deaths and recompute profiles with poses and time frozen. This is a
predictive approximation. No perception or causal claims.

Use only the latest Grovebomb inventory at or before the miss in that
round, at most 320 ticks old. Those snapshots occur on preplant injury
ticks with support on both sides. Missing snapshots and snapshots
without a carrier have zero signals. A transfer, pickup or plant may
have occurred since. A historic carrier's death does not tell us where
the bomb ended up. These demo fields cannot support player advice about
unseen opponents. No later pickups, plant timestamps or site labels.

Base is Carminite Full. Full adds six features oriented toward the
shooter side. Status uses the historical C4 equipped and carrier zone
flags even if the carrier later died. If that player is alive in the
evaluated state, Site uses exp(-distance/700) to the closer approximate
site via Pyromorphite's map routes and that feature times elapsed
seconds. Pressure uses the maximum and sum over surviving CTs of
exp(-3D distance to that player/500). These distances do not establish
visibility. Positions are up to eight ticks old. Spatial joins Site and
Pressure. Support adds maximum and total T teammate proximity to Full.
Available adds snapshot, holder recorded and holder alive flags.
Fresh zeros added features beyond 32 ticks. Decay weights them by
exp(-age/64). Live gates Status on the same survival condition.

Rotate takes another living T at each state, retaining historical flags
and the original carrier survival gate. The fallback is self. Matched
uses the alternative with closest site access. Mean averages all living
T profiles. Wrong_site and Wrong_pressure rotate one input group.
Assign selects an alternate living T at forecast time before removals
and gates the geometry by that player's survival. Old32 and Old64 use
snapshots as of 32 and 64 ticks earlier, still limited to a five-second
lookback from the miss. Before substitutes who held C4 32 ticks before
the same snapshot for geometry only. Prior uses earlier poses instead.
No_time drops only the time product. These are refits.

Frozen and Fixed evaluate the Full coefficients with undeleted C4
features and rotated geometry respectively. Wrong removes other living
players when available. Swap reverses the two casualty probabilities.
Delay uses Mimetite's delayed cues for survival. Chain skips its first
exchange branches. Direct scores the current state without the survival
step. Local prices use the narrower population, Outside the remainder,
First_train the earliest broad miss per round. Ridge 20 unless 5 or
80 is specified. Scaling uses only training rows.

Strict excludes both teams, tournament and map. Teams allows same map.
Maps excludes map only. First selects the earliest eligible miss per
round. Holder requires the recorded carrier alive now. Peer additionally
requires a living alternative. Recent and Stale split Holder at 32 ticks.
Positive Brier gains favor the second method. Fixed predictions with
10,000 paired whole-series bootstrap resamples, unadjusted. Pilots
informed the designs. Alerts use the first crossing per round, highest
probability then. Median seconds to round end on correct calls. Replay
examples chosen after scoring.
"""

import carminitevalue16 as ca
import numpy as np
import pandas as pd
from carminitevalue16 import ad, development, e, g, m, mi, p, py, st, va, wu


def inventory(base):
    stamp = base["r"] * 10**7 + base["t"]
    with np.load(m.OUT / "grovebomb-local.npz") as f:
        key = f["r"] * 10**7 + f["tick"]
        ticks, idx, inverse = np.unique(key, return_index=True, return_inverse=True)
        bank = {}
        for name in ("carry", "zone", "active", "old"):
            raw = f[name]
            np.testing.assert_array_equal(raw, raw[idx][inverse])
            bank[name] = raw[idx]
    for name in ("carry", "old"):
        assert not bank[name][:, 5:].any() and bank[name].sum(1).max() <= 1
    assert not (bank["active"] & ~bank["carry"]).any()
    output = {}
    for delay in (0, 32, 64):
        j = np.searchsorted(ticks, stamp - delay, side="right") - 1
        sel = j.clip(0)
        age = stamp - ticks[sel]
        known = (j >= 0) & (age <= 320)
        assert (age[known] >= delay).all()
        np.testing.assert_array_equal(ticks[sel[known]] // 10**7, base["r"][known])
        carrier = bank["carry"][sel] & known[:, None]
        equipped = bank["active"][sel].any(1) & known
        zone = (bank["zone"][sel] & carrier).any(1)
        output["carry" + str(delay)] = carrier
        output["status" + str(delay)] = np.c_[equipped, zone]
        if delay == 0:
            output.update(known=known, age=np.where(known, age, 999), before=bank["old"][sel] & known[:, None])
    return output


def assign(live, owner):
    mask = live.copy()
    mask[:, 5:] = False
    return mi.l.rotate(mask)[np.arange(len(owner)), owner]


def forms(z, live, wide=True):
    base = ca.forms(z, live, False)["full"]
    side = base[:, 0, None]
    ids = np.arange(len(live))
    time = z["elapsed"]
    carrier = z["carry0"]
    status = z["status0"]
    holder = carrier.argmax(1)
    present = (carrier & live).any(1)

    def spatial(slot, gate, routes="route", distance="straight", width=500):
        access = np.exp(-z[routes][ids, slot].min(1) / 700)
        threat = np.exp(-z[distance][ids, slot, 5:] / width) * live[:, 5:]
        return np.c_[access, access * time, threat.max(1), threat.sum(1)] * gate[:, None]

    raw = spatial(holder, present)
    new = np.c_[status, raw]
    full = np.c_[base, side * new]
    if not wide:
        return dict(full=full)
    alternative = assign(live, holder)
    assert np.all((~present) | (live[:, :5].sum(1) < 2) | (holder != alternative))
    access = np.exp(-z["route"][:, :5].min(2) / 700)
    diff = np.abs(access - access[ids, holder, None])
    candidate = live[:, :5] & (np.arange(5)[None, :] != holder[:, None])
    match = np.where(candidate.any(1), np.where(candidate, diff, np.inf).argmin(1), holder)
    rotate = spatial(alternative, present)
    assigned = assign(z["active"], holder)
    mean = np.zeros_like(raw)
    for j in range(5):
        mean += spatial(np.full(len(holder), j), live[:, j] & present)
    mean /= live[:, :5].sum(1, keepdims=True).clip(1)
    helpers = np.exp(-z["straight"][ids, holder, :5] / 500) * live[:, :5] * (np.arange(5)[None, :] != holder[:, None])
    sup = helpers * present[:, None]
    before = z["before"]
    available = np.c_[z["known"], carrier.any(1), present]
    additions = dict(
        status=status,
        site=raw[:, :2],
        pressure=raw[:, 2:],
        spatial=raw,
        support=np.c_[new, sup.max(1), sup.sum(1)],
        available=np.c_[new, available],
        flags=available,
        live=new * present[:, None],
        fresh=new * (z["age"] <= 32)[:, None],
        decay=new * np.exp(-z["age"][:, None] / 64),
        rotate=np.c_[status, rotate],
        matched=np.c_[status, spatial(match, present)],
        mean=np.c_[status, mean],
        wrong_site=np.c_[status, rotate[:, :2], raw[:, 2:]],
        wrong_pressure=np.c_[status, raw[:, :2], rotate[:, 2:]],
        assign=np.c_[status, spatial(assigned, carrier.any(1) & live[ids, assigned])],
        before=np.c_[status, spatial(before.argmax(1), (before & live).any(1))],
        prior=np.c_[status, spatial(holder, present, "old", "prior")],
        air=np.c_[status, spatial(holder, present, "air")],
        short=np.c_[status, spatial(holder, present, width=250)],
        long=np.c_[status, spatial(holder, present, width=1000)],
        no_time=new[:, [0, 1, 2, 4, 5]],
        no_site=new[:, [0, 1, 4, 5]],
        no_pressure=new[:, :4],
        no_nearest=new[:, [0, 1, 2, 3, 5]],
        no_sum=new[:, :5],
    )
    for lag in ("32", "64"):
        older = z["carry" + lag]
        additions["old" + lag] = np.c_[z["status" + lag], spatial(older.argmax(1), (older & live).any(1))]
    return dict(base=base, full=full, **{key: np.c_[base, side * v] for key, v in additions.items()})


def profiles(sub, a, v, wide=True):
    bank = {}
    for toggle in ((), (a,), (v,), (a, v)):
        live = sub["active"].copy()
        for player in toggle:
            live[np.arange(len(live)), player] = False
        for k, data in forms(sub, live, wide).items():
            bank.setdefault(k, []).append(data)
    return {k: np.stack(v, 1) for k, v in bank.items()}


def designs(base, b):
    geo = py.geography(base)
    geo["past"] = py.r.poses(base)[1]
    for key, name in (("straight", "x"), ("prior", "past")):
        x = geo[name][:, :, :3]
        geo[key] = np.linalg.norm(x[:, None] - x[:, :, None], axis=3)
    geo.update(inventory(base))
    models = forms(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = profiles(sub, b["actor"], b["priority"])
    for k, v in banks.items():
        np.testing.assert_allclose(models[k][i], v[:, 0])
    alt = va.alternatives(sub, b)["wrong"]
    full = banks["full"]
    frozen = full.copy()
    frozen[:, :, -6:] = full[:, :1, -6:]
    wrong = profiles(sub, *alt, False)["full"]
    probes = dict(wrong=wrong, frozen=frozen, fixed=banks["rotate"])
    np.testing.assert_allclose(full[:, 0], wrong[:, 0])
    peer = (sub["carry0"] & sub["active"]).any(1) & (sub["active"][:, :5].sum(1) > 1)
    np.testing.assert_allclose(full[~peer], banks["rotate"][~peer])
    return models, banks, probes, sub


def fit(base, b, arms, w, extra, terms, models, banks, probes, cv):
    # Reuse Stolzite's training splits and survival controls. Its three
    # reference positions here represent Base, Status and Pressure.
    names = {"base": "gear", "status": "armor", "pressure": "spacing"}

    def align(bank):
        return {names.get(k, k): v for k, v in bank.items()}

    pred, state, price = st.fit(base, b, arms, w, extra, terms, align(models), align(banks), probes, cv)
    mapping = {v: k for k, v in names.items()}

    def restore(name):
        for src, dst in mapping.items():
            if name.startswith(src):
                return dst + name[len(src) :]
        return name.removesuffix("_gear") + "_base" if name.endswith("_gear") else name

    scored = {restore(k): v for k, v in pred.items()}
    assert len(scored) == len(pred)
    return scored, state, price


def replay(b, sub, pred, state, price, lead, j, tag):
    row = b["frame"].iloc[j]
    owner = np.flatnonzero(sub["carry0"][j])
    details = "unknown"
    if len(owner):
        k = owner[0]
        alive = sub["active"][j, k]
        ct = sub["active"][j, 5:]
        details = (
            g.slot(k),
            bool(alive),
            np.round(sub["route"][j, k], 1) if alive else (),
            np.round(sub["straight"][j, k, 5:][ct], 1) if alive else (),
        )
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "elapsed",
        round(float(sub["elapsed"][j]), 2),
        "remaining",
        round(float(lead[j]), 2),
        "slots",
        g.slot(b["actor"][j]),
        g.slot(b["priority"][j]),
        "inventory age",
        sub["age"][j],
        "equipped zone",
        sub["status0"][j],
        "carrier live site routes CT distances",
        details,
        "outcome",
        b["outcome"][j],
        "state",
        np.round(state[j], 4),
        "prices",
        np.round(price[j], 4),
        "base status site pressure rotate direct full",
        np.round([pred[k][j] for k in ("base", "status", "site", "pressure", "rotate", "full_direct", "full")], 4),
        flush=True,
    )


def report(rows, b, sub, split, pred, state, price):
    win = b["outcome"][:, 2]
    loss = {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}
    ids = np.arange(len(win))
    first = e.first(b, ids)
    holder = (sub["carry0"] & sub["active"]).any(1)
    peer = holder & (sub["active"][:, :5].sum(1) > 1)
    recent = sub["age"] <= 32
    scopes = dict(
        all=ids,
        first=first,
        holder=ids[holder],
        peer=ids[peer],
        first_peer=first[peer[first]],
        recent=ids[holder & recent],
        stale=ids[holder & ~recent],
    )
    if split == "strict":
        assert abs(loss["base"].mean() - 0.146294) < 1.0e-6
        assert abs(loss["full"].mean() - 0.145102) < 1.0e-6
        assert abs(loss["support"].mean() - 0.145242) < 1.0e-6
        scopes.update(
            t=ids[b["actor"] < 5],
            ct=ids[b["actor"] >= 5],
            repeat=np.setdiff1d(ids, first),
            absent=ids[~holder],
            late=ids[sub["elapsed"] >= 60],
            fresh_peer=ids[peer & recent],
            common32=ids[holder & (sub["carry32"] & sub["active"]).any(1)],
            quiet=ids[holder & ~sub["status0"].any(1)],
        )
    for scope, idx in scopes.items():
        controls = (
            "base",
            "status",
            "no_pressure",
            "no_site",
            "rotate",
            "matched",
            "wrong_pressure",
            "old32",
            "full_direct",
        )
        if scope in ("all", "first"):
            controls = [k for k in pred if k != "full"]
        pairs = [(k, "full") for k in controls] + [
            ("base", "pressure"),
            ("base", "status"),
            ("base_direct", "full_direct"),
        ]
        if scope in ("all", "first", "peer"):
            pairs += [
                ("base5", "full5"),
                ("base80", "full80"),
                ("base", "site"),
                ("base", "spatial"),
                ("base_direct", "base"),
                ("status_direct", "status"),
                ("pressure_direct", "pressure"),
            ]
            pairs += [(k + "_base", k) for k in ("local", "outside", "first_train")]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
        if split == "strict":
            matched = idx[sub["known"][idx]]
            rows.append(
                dict(
                    panel="inventory",
                    split=split,
                    scope=scope,
                    design="full",
                    endpoint="win",
                    n=len(idx),
                    one=pred["full"][idx].mean(),
                    two=win[idx].mean(),
                    matched=len(matched),
                    carrier=sub["carry0"][idx].any(1).sum(),
                    alive=holder[idx].sum(),
                    peer=peer[idx].sum(),
                    equipped=sub["status0"][idx, 0].sum(),
                    zone=sub["status0"][idx, 1].sum(),
                    age_ticks=np.median(sub["age"][matched]) if len(matched) else np.nan,
                )
            )
    print(split, {k: round(float(v.mean()), 6) for k, v in loss.items()}, flush=True)
    if split != "strict":
        return
    lead = wu.remaining(b)
    for key in ("base", "status", "pressure", "full_direct", "full"):
        v = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], win[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001)):
            mask = (v >= lo) & (v < hi)
            if mask.any():
                rows.append(
                    dict(
                        panel="bin",
                        split=split,
                        scope="all",
                        design=key,
                        endpoint="win",
                        threshold=lo,
                        n=mask.sum(),
                        one=v[mask].mean(),
                        two=win[mask].mean(),
                    )
                )
        for tag, val, target in (("win", v, win), ("loss", 1 - v, 1 - win)):
            idx = e.first_crossing(b, val, 0.8)
            ok = target[idx] > 0
            if not len(idx):
                continue
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="round",
                    design=key,
                    endpoint=tag,
                    threshold=0.8,
                    n=len(idx),
                    one=val[idx].mean(),
                    two=ok.mean(),
                    count=ok.sum(),
                    rounds=len(first),
                    median_s=np.median(lead[idx[ok]]) if ok.any() else np.nan,
                )
            )
            if key == "full":
                for label, mask in (("hit", ok), ("miss", ~ok)):
                    q = idx[mask & peer[idx]]
                    if len(q):
                        delta = v - pred["base"]
                        j = q[np.argmax(delta[q] if tag == "win" else -delta[q])]
                        replay(b, sub, pred, state, price, lead, j, tag + " " + label)
    for key in ("base", "status", "no_pressure", "rotate", "wrong_pressure", "old32", "wrong", "full_direct"):
        diff = np.abs(pred[key] - pred["full"])
        rows.append(
            dict(
                panel="change",
                split=split,
                scope="all",
                design=key,
                endpoint="win",
                n=len(ids),
                one=diff.mean(),
                two=diff.max(),
                count=(diff >= 0.05).sum(),
            )
        )
    for key in ("base", "rotate", "wrong_pressure"):
        idx = ids[peer]
        j = idx[np.argmax(np.abs(pred["full"][idx] - pred[key][idx]))]
        replay(b, sub, pred, state, price, lead, j, key + " largest change")


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, probes, sub = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        results = fit(base, b, arms, w, extra, branch["full"], models, banks, probes, cv)
        report(rows, b, sub, split, *results)
    pd.DataFrame(rows).to_csv(m.OUT / "fornacitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
