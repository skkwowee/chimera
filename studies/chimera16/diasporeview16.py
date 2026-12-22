"""Diaspore. Does a potential cue arrive while a helper can answer?

Development only, Nephrite subset of Chrysoberyl with inventory exactly
at a nonfatal firearm injury and 32 ticks later. No intervening deaths.
Only friendly item fields, anonymous potential reports, estimated vision,
public counts and own movement enter predictors. Use every surviving
helper of the recipient. Verify loaded-item flags against separate poses.

Primary: lower sum of squared errors per injury for individual Clean
in the strict split when adding all weapon and cue interactions to
Chrysoberyl aligned. Clean means landing firearm HP on the original
shooter, taking none from them and surviving for five seconds after
the pause or to earlier round end. Risk means taking firearm HP from
that shooter without hitting them. Late and delayed_risk also require
no personal gunfire, gun HP or death in ticks 1..63. Stable adds a
durable favorable casualty balance from +3 through +5 to late. Urgent
is a first shot in ticks 1..63 before incoming gun HP or death.
Burst is any shot by tick 16. Helpers need not act to enter scoring.

Base includes estimated hearing at impact, coarse turns to that sector,
movement, static line access, ammo and positive clip/no reload, current
scope, recent firing flag and estimated screen history. Detail adds
scope/reload transitions and low ammo. Types adds class and class change.
Class 1 is rifle, 2 lighter sniper or auto-sniper, 3 AWP, 4 other gun,
0 nongun. Gaps adds exact recent gunfire ages, counts and intershot time.
Kit adds helmet, stocked rifles/snipers and a loaded unflashed gun flag.
No timer or precise switch tick available. Lag uses earlier readings.
Mix interacts recent fire, readiness, flash and class with anonymous
gun and step alignment and projected access. Lag uses equipment/gaps
at impact, peer rotates among living helpers when possible, stale
keeps weapon state but uses the preceding half-second yaw change
for cue interactions. Nocue drops cue interactions only, leaving clip
and class interactions with static access and quiet state. Nogun
and nostep remove one cue interaction channel each. Quiet requires
no shot or incoming gun HP since injury and no estimated opponent
screen at impact or 8/16 ticks later. First_quiet also requires
a possible anonymous gun report at impact. Observed gun restricts
those clocks to helpers within 1400 units of the injury. Gains in
observed rows are clean rate minus predicted by base. Gains in
score rows are reductions in summed Brier score per injury.
Subset uses cached exact Nephrite kit for reproducible timing.

Strict excludes both teams, event and map; teams permits map; maps only
excludes map. Repeated injury windows overlap. Bootstrap series with
fixed forecasts. First alerts take one per round by score threshold.
Secondary analyses exploratory. No proof of audibility or actual perception.
"""

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from cerussiteview16 import design, geometry, labels
from chrysoberylview16 import features, targets
from dahliaview16 import forecast
from foxgloveview16 import matrix
from history16 import OUT, development
from lazuliteview16 import assemble
from rotateroute16 import bootstrap


def select(t):
    with np.load(OUT / "nephritekit-local.npz") as kit:
        idx = pd.MultiIndex.from_arrays([t["r"], t["clock"] - 32, t["j"]]).get_indexer(
            pd.MultiIndex.from_arrays([kit["r"], kit["tick"], kit["v"]])
        )
        assert (idx >= 0).all()
        return {key: val[idx] for key, val in t.items()}, np.stack([kit["kit0"], kit["kit32"]], axis=1)


def shooting():
    events = np.load(OUT / "popfire-local.npz")["events"]
    ev = events[(events[:, 5] == 2) & (events[:, 4] == 1) & (events[:, 2] >= 0)]
    keys = np.sort((ev[:, 0] * 10 + ev[:, 2]) * 1000000 + ev[:, 1])
    return keys


def arm(t, z, gear, keys, u):
    b, k = z["b"], z["k"]
    x = gear[:, u]
    a = t["now" if u else "was"][b, k]
    prev = t["was" if u else "old"][b, k]
    pos = (z["r"] * 10 + t["order"][b, k]) * 1000000 + z["clock"] - 32 * (1 - u)
    end = np.searchsorted(keys, pos, side="right")
    keys0 = np.r_[-(10**12), -(10**12), keys]
    recent = pos - keys0[end + 1]
    older = pos - keys0[end]
    assert (recent >= 0).all()
    if u:
        np.testing.assert_array_equal(recent < 32, z["activate"])
    age = recent.clip(0, 128)
    gap = (older - recent).clip(0, 128)
    count = np.column_stack([end - np.searchsorted(keys, pos - cut, side="right") for cut in [8, 32, 64, 128]])
    firearm = x[:, 2] > 0
    family = np.select([x[:, 4] > 0, x[:, 8] > 0, x[:, 6] > 0, firearm], [1, 3, 2, 4], default=0)
    loaded = firearm & (a[:, 8] > 0) & (a[:, 9] == 0)
    np.testing.assert_array_equal(loaded, x[:, 16] > 0)
    flash = a[:, 14] > 0
    ready = loaded & ~flash
    detailed = np.c_[
        a[:, 8].clip(0, 40) / 30,
        (a[:, 8] > 0) & (a[:, 8] < 6),
        a[:, 9],
        prev[:, 9],
        prev[:, 10],
        a[:, 10],
        prev[:, 10] != a[:, 10],
        prev[:, 9] != a[:, 9],
        (prev[:, 8] - a[:, 8]).clip(-10, 10) / 10,
        flash,
    ]
    types = np.c_[np.eye(5)[family][:, 1:], loaded, a[:, 10] * ((family == 2) | (family == 3))]
    kit = np.c_[ready, x[:, 0], x[:, 5], x[:, 7], x[:, 9]]
    history = np.c_[
        age / 128,
        np.exp(-age / 8),
        age < 8,
        age < 16,
        age < 64,
        count.clip(0, 16) / 8,
        (older < 128) * gap / 32,
        (older < 128) & (gap < 10),
        age == 0,
    ]
    context = np.c_[
        ready, ~loaded, a[:, 8] <= 3, age < 16, family == 1, (family == 2) | (family == 3), a[:, 9], a[:, 10], flash
    ]
    status = dict(family=family, ready=ready, loaded=loaded, age=age)
    return dict(detail=detailed, types=types, gaps=history, kit=kit), context, status


def blocks(t, z, gear, m, forms):
    b, k = z["b"], z["k"]
    keys = shooting()
    now, c, state = arm(t, z, gear, keys, 1)
    past, _, _ = arm(t, z, gear, keys, 0)
    z.update(state)
    opts = np.full((len(t["r"]), 5), -1)
    opts[b, k] = np.arange(len(b))
    ix = opts[b[:, None], (k[:, None] + np.arange(1, 6)) % 5]
    peer = ix[np.arange(len(b)), (ix >= 0).argmax(1)]
    cue = t["heard"][b, k]
    signal = t["sector"][b, k]

    def cross(a, turn):
        pointing = (cosine(signal - turn[:, None]) > 0.7) & cue
        triggers = np.c_[cue, pointing, z["reach"] <= 250, z["quiet"]]
        return (a[:, :, None] * triggers[:, None, :]).reshape(len(b), -1)

    delta = z["turn"]
    old = wrap(t["was"][b, k, 3] - t["old"][b, k, 3])
    changed = (gear[:, 0, [2, 4, 6, 8]] != gear[:, 1, [2, 4, 6, 8]]).any(1)
    z["changed"] = changed
    fields = dict(
        base=m[:, forms["aligned"]],
        **now,
        change=changed[:, None],
        other=np.column_stack(list(now.values()))[peer],
        lag=np.column_stack(list(past.values())),
        interaction=cross(c, delta),
        prior=cross(c, old),
        permuted=cross(c[peer], delta),
    )
    # Hold the angle and motion main effects fixed. Remove specific
    # readiness interactions, keeping the rest of the design intact.
    cells = fields["interaction"].reshape(len(b), -1, 6)
    for name, cols in [("nocue", [4, 5]), ("nogun", [0, 2, 4, 5]), ("nostep", [1, 3, 4, 5])]:
        fields[name] = cells[:, :, cols].reshape(len(b), -1)
    spec = "base detail types gaps kit change"
    variants = dict(
        base="base",
        detail="base detail",
        types="base detail types change",
        kit="base detail kit",
        gap="base detail gaps",
        state=spec,
        mix=spec + " interaction",
        stale=spec + " prior",
        wrong=spec + " permuted",
        nocue=spec + " nocue",
        nogun=spec + " nogun",
        nostep=spec + " nostep",
        peer="base other",
        old="base lag",
        current="base detail types gaps kit",
        no_gap="base detail types kit change",
        no_type="base detail gaps kit",
        no_kit="base detail types gaps change",
    )
    for name in fields:
        if name != "base":
            fields[name] = fields[name].astype(float) / 2
    return matrix(fields, variants)


def assess(d, t, z, y, p, split, rows):
    b = z["b"]
    n = len(t["r"])
    ci = bootstrap(d, t["r"])
    for label, v in y.items():
        loss = {name: np.bincount(b, (pred[label] - v) ** 2) for name, pred in p.items()}
        for model, ref in [
            ("mix", "base"),
            ("mix", "state"),
            ("mix", "nocue"),
            ("mix", "nogun"),
            ("mix", "nostep"),
            ("state", "base"),
            ("mix", "stale"),
            ("mix", "wrong"),
            ("current", "old"),
            ("current", "peer"),
            ("state", "no_gap"),
            ("state", "no_kit"),
            ("state", "no_type"),
            ("detail", "base"),
            ("types", "detail"),
            ("gap", "detail"),
            ("kit", "detail"),
        ]:
            if label not in ("clean", "risk", "urgent", "burst", "late") and model != "mix":
                continue
            rows.append(
                dict(
                    scope="score",
                    split=split,
                    label=label,
                    model=model,
                    reference=ref,
                    n=n,
                    hits=v.sum(),
                    rate=v.sum() / n,
                    pred=p[model][label].sum() / n,
                    loss=loss[model].mean(),
                    **ci(loss[ref] - loss[model]),
                )
            )
    for kind, subset in {"quiet": z["quiet"], "continuing": z["age"] < 32}.items():
        ids = np.flatnonzero(subset)
        stats = bootstrap(d, z["r"][ids])
        for label in ("clean", "risk", "urgent", "burst"):
            v = y[label][ids]
            q = p["mix"][label][ids]
            for ref in ("base", "nocue", "stale", "wrong"):
                h = p[ref][label][ids]
                rows.append(
                    dict(
                        scope=kind,
                        split=split,
                        label=label,
                        model="mix",
                        reference=ref,
                        n=len(ids),
                        hits=v.sum(),
                        rate=v.mean(),
                        pred=q.mean(),
                        loss=((q - v) ** 2).mean(),
                        **stats((h - v) ** 2 - (q - v) ** 2),
                    )
                )
    for maskname, mask in dict(all=b >= 0, quiet=z["quiet"] & z["noise"]).items():
        for label, threshold in (("clean", 0.1), ("risk", 0.15), ("late", 0.05), ("urgent", 0.35), ("burst", 0.25)):
            q = p["mix"][label]
            a = first(z["r"], z["clock"], q, mask & (q >= threshold))
            if len(a) < 15:
                continue
            v = y[label][a]
            lag = (z["give"] if label in ("clean", "late") else z["take"] if label == "risk" else z["fire"])[a[v]]
            rows.append(
                dict(
                    scope="first_" + maskname,
                    split=split,
                    label=label,
                    model="mix",
                    n=len(a),
                    hits=v.sum(),
                    cut=threshold,
                    pred=q[a].mean(),
                    rate=v.mean(),
                    median=np.median(lag) / 64 if len(lag) else np.nan,
                    clean=y["clean"][a].sum(),
                    risk=y["risk"][a].sum(),
                    stable=y["stable"][a].sum(),
                    **bootstrap(d, z["r"][a])(v.astype(float)),
                )
            )
    if split != "strict":
        return
    possible = z["noise"] & z["quiet"] & (z["gap"] < 1400)
    for group, mask in dict(
        all=b >= 0, gun=possible, step=z["quiet"] & t["heard"][b, z["k"], 0], aligned=possible & z["aligned"]
    ).items():
        for name, test in dict(
            all=b >= 0,
            loaded=z["loaded"],
            off=~z["loaded"],
            ready=z["ready"],
            low=z["loaded"] & (t["now"][b, z["k"], 8] <= 3),
            changed=z["changed"],
            rifle=z["family"] == 1,
            sniper=(z["family"] == 2) | (z["family"] == 3),
            recent=z["age"] < 16,
            scoped=t["now"][b, z["k"], 10] > 0,
            reload=t["now"][b, z["k"], 9] > 0,
        ).items():
            a = np.flatnonzero(mask & test)
            if len(a) < 20:
                continue
            v = y["clean"][a]
            rows.append(
                dict(
                    scope="observed_" + group,
                    split=split,
                    label="clean",
                    model=name,
                    reference="base",
                    n=len(a),
                    hits=v.sum(),
                    rate=v.mean(),
                    risk=y["risk"][a].sum(),
                    late=y["late"][a].sum(),
                    fired=y["urgent"][a].sum(),
                    early=(z["fire"][a] <= 16).sum(),
                    stable=y["stable"][a].sum(),
                    pred=p["mix"]["clean"][a].mean(),
                    **bootstrap(d, z["r"][a])(v - p["base"]["clean"][a]),
                )
            )
    for label, eligible in (
        ("urgent", possible & y["urgent"] & y["clean"]),
        ("burst", z["loaded"] & (z["age"] < 16) & ~y["burst"]),
        ("late", y["late"] & possible),
    ):
        m = eligible & z["noise"]
        if not m.any():
            continue
        q = p["mix"][label]
        i = np.flatnonzero(m)[np.argmax(abs(q[m] - p["base"][label][m]))]
        row = d.iloc[z["r"][i]]
        j = b[i]
        print(
            label,
            row.demo,
            row["round"],
            t["seconds"][j],
            "victim/helper",
            t["j"][j] + 1,
            t["order"][j, z["k"][i]] + 1,
            "family,age",
            z["family"][i],
            z["age"][i],
            "bearing,turn",
            z["sector"][i],
            z["turn"][i],
            "base/mix",
            p["base"][label][i],
            q[i],
            "fire/give/take/dt",
            z["fire"][i],
            z["give"][i],
            z["take"][i],
            z["dt"][i],
            "won",
            z["won"][i],
        )


def main():
    d = development()[0]
    t = assemble(d)
    t, kit = select(t)
    b, k = np.where(t["ally"])
    gear = kit[b, :, t["order"][b, k]]
    _, give, take, side = labels(d, t, b, k)
    x, f, z = design(t, b, k, *geometry(d, t, b, k))
    m, forms = features(t, z, x, f)
    x, f = blocks(t, z, gear, m, forms)
    vals = targets(t, z, give, take, side)
    y = {
        key: vals[label]
        for key, label in dict(
            clean="any_clean",
            risk="any_risk",
            late="clean",
            delayed_risk="risk",
            stable="stable",
            urgent="urgent",
            open="open",
        ).items()
    }
    y["burst"] = z["fire"] <= 16
    print(len(b), len(t["r"]), np.bincount(z["family"]), z["ready"].sum(), flush=True)
    rows = []
    for split, p in forecast(d, z, x, f, y):
        assess(d, t, z, y, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "diasporeview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
