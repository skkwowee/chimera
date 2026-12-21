"""Who protects a dangerous lane if the first exchange costs that player?

For every opponent, estimate present threat from aim, readiness, recent
position, sight opportunity and directed route proximity. Weight each
teammate's line to that opponent by threats to everyone else on their
side and by an explicit redundancy discount. Also score sole occupation
of the two sites or support around the carrier. A soft screen is a
descriptive index, never a measured probability or evidence of attention.

Use the 29 time, side, response, survival states from Keel and the
five-second projected law from Pineprice. Before integrating over all
possible first pairs, fit outer-training win payoffs for branch-specific
shifts of remaining numbers and role-weighted losses. Each possible
victim and surviving or dead shooter differs from their living side mean.
Reassign both roles to teammates or substitute the prior second, keeping
the present roster and same cutoff site order. No future identity enters
a held forecast. 'audit' uses observed branches only to check payoff fit.

Clock and review are distinct previously fitted Quay estimates.
To isolate whether unequal branch values warrant softer or sharper
forecasts, compare the branch probability mean against its log-odds mean
and measure the fraction of marginal binary variance explained by branching.
These post hoc alternatives follow the first role and count comparisons.
'limited' applies half of the difference between mean branch log odds
and log odds of the branch mean, less half the between-branch variance
fraction times the Quay logit. Apply when either team has at most two
alive. This schedule, weighting and comparison follow inspection of the
same held panels. No independent inference is implied. 'safe' holds all
Quay flow masses fixed and respects their implied winner bounds.
Within the same limits, 'strong' doubles that adjustment. 'curve'
omits the variance subtraction. Slope controls simply increase
current log odds by 5 to 20 percent in the same short-handed cases.
'calm' sharpens by half the between-branch variance fraction.
'add' always adds half of the shift from the plain 29-branch regression.
'specific' contrasts only with the same regression with casualty counts. All
specifications and blends are exploratory across overlapping development
panels. Intervals resample series holding predictions fixed.
Run --split on each panel then --score, or no arguments for everything.
"""

import argparse
import time

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from keelearly16 import odds, solve
from keelnet16 import DIED, REPLY, scheme
from keelpay16 import marks, sample
from larchearly16 import LINK, WIN, joint
from marshearly16 import adjust
from order16 import weights
from pineprice16 import mass
from scipy.special import expit
from tidetail16 import intervals


def path(split):
    return OUT / f"reedearly-{split}-local.npz"


def setup():
    d, h = development()[:2]
    z, code, group = sample(d)
    r = z["r"]
    n = len(r)
    live = z["valid"].reshape(n, 10, 5).any(2)
    count = live.reshape(n, 2, 5).sum(2)
    frame = d.iloc[r]
    age = frame.seconds.to_numpy()
    left = 115 - age
    prior = h[r, -3::2]
    np.testing.assert_array_equal(live, prior[:, 1, :, 5] > 0)
    path0 = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r, :, :, :, 3]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -3::2]
    held = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -3::2]
    with np.load(OUT / "pastview-local.npz") as f:
        possible = f["possible"][r, -3::2]
        blind = f["flash"][r, -3::2] > 0
    with np.load(OUT / "pressgrid-local.npz") as f:
        dist = f["dist"][r, :, -2:, :, 0]
    with np.load(OUT / "pinegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        base = f["value"]
    c = inv[:, 1, :, 0] > 0
    near = np.exp(-dist[:, :, -1] / 900)
    focus = np.where(
        c.any(1), (c[:, None] * near).sum(2).argmax(1), (near[:, :, :5] * live[:, None, :5]).sum(2).argmax(1)
    )
    s = np.arange(10) // 5
    ally = s[:, None] == s
    row = np.arange(n)
    enemy = (~ally) & live[:, :, None] & live[:, None]
    sign = np.where(s == 0, 1, -1)

    def collect(k):
        pose = prior[:, k]
        eq = inv[:, k]
        weapon = held[:, k]
        carrier = eq[:, :, 0] > 0
        active = (weapon[:, :, 0] >= 4) & (weapon[:, :, 1] > 0) & (weapon[:, :, 2] == 0) & ~blind[:, k]
        hp = pose[:, :, 5] / 100
        gear = (pose[:, :, 7] / 5000).clip(0, 1)
        value = (0.24 + 0.23 * np.sqrt(hp) + 0.23 * gear + 0.30 * active) * live
        ammo = eq[:, :, 1:6].sum(2) / 4
        near = np.exp(-path0[:, k] / 650)
        aim = np.exp(-degrees(pose) / 20)
        view = possible[:, k].astype("f")
        # Soft influence i -> j. Product excludes i to measure the
        # remaining cover, with an upper cap for numerical stability.
        line = (0.22 * near + 0.26 * near * aim + 0.24 * view + 0.24 * view * aim) * enemy * value[:, :, None]
        residual = np.prod(1 - line, axis=1)
        other = residual[:, None] / (1 - line)
        threat = line.transpose(0, 2, 1)
        friends = threat.sum(1)[:, None] - threat
        unique = (line * other).sum(2)
        shield = (line * other * friends).sum(2)
        contested = (line * friends).sum(2)
        danger = (threat * other).sum(2)

        # Leave one out of collective influence around each location.
        def solo(u):
            presence = (0.9 * u * value).clip(0, 0.95)
            team = (1 - presence).reshape(n, 2, 5).prod(2)
            return presence * team[:, s] / (1 - presence)

        site = np.exp(-dist[:, :, k] / 750)
        main = site[row, focus]
        reserve = site[row, 1 - focus]
        vicinity = (near * carrier[:, None]).sum(2)
        vicinity = np.where(carrier, 1, vicinity)
        helper = (near * ally * ~np.eye(10, dtype=bool) * value[:, :, None]).max(1)
        escort = vicinity * (~carrier)
        fields = (
            np.stack(
                [
                    hp,
                    gear,
                    ammo,
                    active,
                    carrier,
                    helper,
                    2 * solo(main),
                    2 * solo(reserve),
                    2 * solo(escort),
                    carrier * (1 - helper),
                    unique,
                    danger,
                    4 * shield,
                    3 * contested,
                    2 * (line * threat).sum(2),
                    2 * (line * other * vicinity[:, None]).sum(2),
                    2 * (line * other * main[:, None]).sum(2),
                ],
                2,
            ).astype("f")
            * live[:, :, None]
        )
        total = fields.reshape(n, 2, 5, -1).sum(2)
        rel = (fields - total[:, s] / count[:, s, None]) * live[:, :, None]
        np.testing.assert_allclose(rel.reshape(n, 2, 5, -1).sum(2), 0, atol=2e-6)
        return rel.astype("f"), total

    current, total = collect(1)
    old, _ = collect(0)
    alt = np.where(live, rotate(live), np.arange(10))
    np.testing.assert_array_equal(np.sort(alt, 1), np.broadcast_to(np.arange(10), alt.shape))
    swap = current[row[:, None], alt]
    bank = dict(role=current, prior=old, peer=swap, screen=np.concatenate([current[:, :, :10], swap[:, :, 10:]], 2))
    base = np.c_[base, total.reshape(n, -1)].astype("f")
    assert np.isfinite(base).all()
    opening = z["pos"][:, 0]
    ok = opening < 50
    slot = np.minimum(opening, 49)
    dead = DIED[(code - 1) % 7]
    sign0 = sign[I[slot]] * ok
    a = current[row, J[slot]]
    b = current[row, I[slot]]
    action = np.c_[a, b * (1 - dead)[:, None], b * dead[:, None]] * sign0[:, None]
    # Count minimum known casualties from the first two gun kills and
    # the opening shooter's death. An 'other' kill could kill that
    # shooter after the trade limit, so allow overlap in that branch.
    rep = np.r_[0, np.tile(REPLY, 4)]
    fell = np.r_[0, np.tile(DIED, 4)]
    tfirst = np.repeat([True, False, True, False], 7)
    lead = np.r_[0, np.where(tfirst, 1, -1)]
    attack = np.maximum(fell, (rep >= 2).astype(int))
    defend = (lead != 0).astype(int) + (rep == 1)
    loss = np.stack([np.where(lead == 1, attack, defend), np.where(lead == 1, defend, attack)], 1)
    remaining = count[:, None] - loss[None]
    assert (remaining[row, code] >= 0).all()
    after = remaining.clip(0)
    pressure = np.exp(-left / 25)[:, None, None]

    def effect(u):
        delta = u - u[:, :1]
        return delta[:, :, 0] - delta[:, :, 1]

    branch = np.stack(
        [
            effect(np.log(0.25 + after)),
            effect(np.sqrt(after)),
            effect((after > 0) * 3),
            effect((after > 1) * 2),
            effect(pressure * after * 4),
            effect(pressure * (after > 0) * 6),
            effect(1 / (after + 1) * 4),
            effect(pressure * np.log(0.25 + after) * 2),
            (lead[None] * np.ones((n, 1))) * (count.min(1) <= 2)[:, None],
        ],
        2,
    ).astype("f")
    return dict(
        r=r,
        frame=frame,
        group=group,
        y=frame.win.to_numpy(int),
        x=base,
        action=action,
        code=code,
        branch=branch,
        slot=slot,
        bank=bank,
        ok=ok,
        valid=z["valid"],
        dead=dead,
        small=count.min(1) <= 2,
    )


def fit(z, split):
    start = time.perf_counter()
    with np.load(FILE) as f:
        train, test = f[split + "_train"], f[split + "_test"]
        np.testing.assert_array_equal(z["r"], f["r"])
    use = test.any(0)
    np.testing.assert_array_equal(use, test.sum(0))
    w = scheme(z["group"], train, test, "round")
    r = z["r"][use]
    n = len(r)
    x = z["x"]
    b = x.shape[1]
    marks0 = marks()["full"]
    c = b + marks0.shape[1]
    m = z["branch"].shape[2] + c
    allrows = np.arange(len(x))
    raw = np.c_[x, marks0[z["code"]], z["branch"][allrows, z["code"]], z["action"]].astype("f")
    co = {k: np.full((n, j + 1), np.nan) for k, j in dict(plain=c, count=m, role=raw.shape[1]).items()}
    names = z["frame"].series.to_numpy()
    for i, (a, v) in enumerate(zip(train, test, strict=True)):
        assert not set(names[a]) & set(names[v])
        loc = x[a].mean(0)
        scale = x[a].std(0).clip(0.08)
        design = raw[a]
        design[:, :b] = (design[:, :b] - loc) / scale
        for result in co.values():
            coeff = solve(design[:, : result.shape[1] - 1], z["y"][a], w[i, a].astype(float), 65)
            coeff[:b] /= scale
            coeff[-1] -= loc @ coeff[:b]
            result[v[use]] = coeff
        if i % 15 == 0:
            print(split, i, round(time.perf_counter() - start, 1), flush=True)
    q, none = mass(split, r)
    np.testing.assert_allclose((q.sum((1, 3)) * ~z["valid"][use]), 0, atol=1.0e-7)
    law = np.c_[none, q.reshape(n, 2, 2, 25, 7).sum(3).reshape(n, 28)]
    np.testing.assert_allclose(law.sum(1), 1, atol=1.0e-7)
    ix = np.arange(n)
    seen = z["code"][use]
    s = z["slot"][use]
    dead = z["dead"][use]
    sign = np.where(I < 5, 1.0, -1.0)
    pred = dict(r=r, opening=z["ok"][use], small=z["small"][use], active=1 - none)
    for key, coeff in co.items():
        val = ((x[use] * coeff[:, :b]).sum(1) + coeff[:, -1])[:, None] + coeff[:, b:c] @ marks0.T
        if key != "plain":
            val += np.einsum("nbj,nj->nb", z["branch"][use], coeff[:, c:m])
        label = key if key != "role" else "mean"
        pred[label] = (law * expit(val)).sum(1)
        pred["audit_" + label] = expit(val[ix, seen])
        pred["geo_" + label] = (law * val).sum(1)
        pred["var_" + label] = (law * expit(val) ** 2).sum(1) - pred[label] ** 2
        if key != "role":
            continue
        for k, features in z["bank"].items():
            effect = features[use] @ coeff[:, m:-1].reshape(n, 3, -1).transpose(0, 2, 1)
            result = none * expit(val[:, 0])
            linear = none * val[:, 0]
            second = none * expit(val[:, 0]) ** 2
            captured = effect[ix, J[s], 0] + effect[ix, I[s], 1 + dead]
            pred["audit_" + k] = expit(val[ix, seen] + sign[s] * captured * pred["opening"])
            for st in range(0, n, 640):
                sl = slice(st, st + 640)
                f = effect[sl]
                shared = val[sl, 1:].reshape(len(f), 2, 2, 7)
                addition = f[:, J, 0, None] + f[:, I, :][:, :, 1 + DIED]
                logits = shared[:, :, I // 5, :] + addition[:, None] * sign[None, None, :, None]
                linear[sl] += (q[sl] * logits).sum((1, 2, 3))
                prob = expit(logits)
                result[sl] += (q[sl] * prob).sum((1, 2, 3))
                second[sl] += (q[sl] * prob**2).sum((1, 2, 3))
            pred[k] = result
            pred["geo_" + k] = linear
            pred["var_" + k] = second - result**2
            assert pred["var_" + k].min() > -1e-7
            if k == "role":
                np.testing.assert_allclose(
                    pred["audit_role"], expit(np.sum(coeff[:, :-1] * raw[use], 1) + coeff[:, -1]), atol=1e-7
                )
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez(path(split), **pred)
    print(split, n, round(time.perf_counter() - start, 1), flush=True)


def evaluate(s, policy, p, clock):
    with np.load(OUT / f"quayearly-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(p["r"], f["r"])
        past = f["phase_full"]
    ref = past @ WIN
    pred = {"quay": ref}
    limit = np.c_[past[:, 5], 1 - past[:, 4]]
    for k in ("plain", "count", "role", "peer", "prior", "screen", "mean"):
        pred[k] = p[k]
        if k == "plain":
            continue
        if k != "count":
            shift = odds(p[k]) - odds(p["count"])
            pred["specific_" + k] = adjust(ref, 0.5 * shift)
        shift = odds(p[k]) - odds(p["plain"])
        pred["add_" + k] = adjust(ref, 0.5 * shift)
        pred["late_" + k] = adjust(ref, 0.5 * shift * (clock > 30))
        pred["joint_" + k] = np.clip(pred["add_" + k], limit[:, 0], limit[:, 1])
        pred["shrink_" + k] = adjust(ref, -0.25 * shift)
    log = odds(ref)
    short = p["small"]
    out = {}
    for k in ("plain", "count", "role", "prior", "peer"):
        chance = p[k]
        v = p["var_" + k] / (chance * (1 - chance)).clip(min=1e-8)
        assert v.max() < 1.00001
        diff = p["geo_" + k] - odds(chance)
        residual = diff - v * log
        for key, effect in dict(
            limited=residual * short,
            quarter=0.5 * residual * short,
            whole=2 * residual * short,
            other=residual * (~short),
            every=residual,
            geo=diff * short,
            variance=-v * log * short,
            own=(diff - v * odds(chance)) * short,
            swing=(v * (odds(chance) - log)) * short,
        ).items():
            pred[key + "_" + k] = adjust(ref, 0.5 * effect)
        flow = past @ LINK
        live = past[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
        val = joint(flow, live, pred["limited_" + k])
        pred["safe_" + k] = val @ WIN
        out["safe_" + k] = val
        if k == "count":
            for name, point in dict(
                curve=pred["geo_count"],
                strong=pred["whole_count"],
                slope05=adjust(ref, 0.05 * log * short),
                slope10=adjust(ref, 0.1 * log * short),
                slope15=adjust(ref, 0.15 * log * short),
                slope20=adjust(ref, 0.20 * log * short),
                calm=adjust(ref, 0.5 * v * log * short),
            ).items():
                final = joint(flow, live, point)
                pred[name] = final @ WIN
                out[name] = final
    np.savez(OUT / f"reedearly-{s}-{policy}-local.npz", r=p["r"], **out)
    return pred


def report():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            p = dict(f)
        r = p["r"]
        frame = d.iloc[r].reset_index(drop=True)
        seconds = frame.seconds.to_numpy()
        y = frame.win.to_numpy(int)
        for policy in ("clock", "review"):
            pred = evaluate(split, policy, p, seconds)
            for scope, sel in [
                ("all", r >= 0),
                ("early", seconds <= 30),
                ("later", seconds > 30),
                ("short", p["small"]),
                ("danger", p["active"] > 0.60),
                ("audit", p["opening"]),
            ]:
                sub = frame.iloc[sel]
                w = weights(sub) if policy == "review" else np.ones(len(sub)) / len(sub)
                pairs = [
                    ("plain", "count"),
                    ("count", "role"),
                    ("peer", "role"),
                    ("prior", "role"),
                    ("mean", "role"),
                    ("screen", "role"),
                    ("plain", "role"),
                ]
                if scope == "audit":
                    pairs = [("audit_" + a, "audit_" + b) for a, b in pairs]
                    local = p
                else:
                    local = pred
                    prefixes = (
                        ["add_", "late_", "joint_", "specific_", "shrink_"] if scope == "all" else ["add_", "specific_"]
                    )
                    for prefix in prefixes:
                        pairs.extend(
                            [("quay", prefix + k) for k in ("count", "role", "peer", "prior") if prefix + k in local]
                        )
                        pairs.extend(
                            [
                                (prefix + k, prefix + "role")
                                for k in ("count", "peer", "prior", "mean", "screen")
                                if prefix + k in local
                            ]
                        )
                    pairs.extend(
                        [
                            ("quay", k + "_count")
                            for k in (
                                "limited",
                                "quarter",
                                "whole",
                                "safe",
                                "every",
                                "other",
                                "geo",
                                "variance",
                                "own",
                                "swing",
                            )
                        ]
                    )
                    for key in ("limited_", "safe_"):
                        pairs.extend([("quay", key + k) for k in ("plain", "role")])
                        pairs.extend([(key + k, key + "role") for k in ("count", "peer", "prior")])
                        pairs.append((key + "plain", key + "count"))
                    pairs.extend([(key + "_count", "limited_count") for key in ("geo", "variance", "own", "swing")])
                    controls = ["slope05", "slope10", "slope15", "slope20", "calm"]
                    pairs.extend([("quay", k) for k in controls + ["strong", "curve"]])
                    pairs.extend([(k, j) for k in controls for j in ("safe_count", "curve", "strong")])
                losses = {k: np.square(local[k][sel] - y[sel]) for k in {x for a in pairs for x in a}}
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
                            before=w @ local[a][sel],
                            after=w @ local[b][sel],
                            observed=w @ y[sel],
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "reedearly.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='quay' and model in ['safe_count']").to_string(index=False))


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
