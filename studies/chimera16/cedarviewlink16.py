"""Which helper exchanges firearm HP with a fallen ally's killer?

Player-view development study. Beech rows at first 8-tick sample strictly
after teammate death. Friendly inventory, movement and last estimated
sight assumed shared. Attribution to actual killer is a label only.
No unseen rival position, telemetry or identity enters inputs. Blind
requires no estimated sight at -16,-8,0 and no gunfire -23..0. Public
roster confirms killer alive at pause. Labels through death+128 or end.
Proxy sight, footsteps and gunfire cannot establish perception or intent.

Link requires dealing or receiving gun HP with the original killer.
Unlinked means only other opposing contacts. Bystander means no gun HP
exchanged, even if firing. Survive is killing the killer by firearm and
living through the horizon. Back means trading then dying. Lost is dying
after linked contact or on its tick without a trade. It need not be the
killer who inflicts the fatal hit. Ahead requires link after 32 ticks
with no own shot or gun contact in first 16. Delays in ticks from the
pause, 999 missing. Retrospective win contrasts are not causal.

P is Beech's full state with friendly support, projected movement, nominal
sight and unmatched acoustic bins. Step and Gun add only one type to the
team totals. Latest uses the last eight ticks and stale sound uses the
third-most recent bin. Wrong sound substitutes a cyclic teammate. Path
adds three static ray directions from the deceased's last eye toward
their last estimated contact or 600 units down gaze, offset ±12 degrees
at three depths each. Retain samples accessible from both that eye and
the helper at present or after linear extrapolation by 16 or 32 ticks.
Static omits future probes. Reverse negates motion. Lag and Wrong use
the previous increment and next living peer, falling back to self.
Rotate turns the corridor 90 degrees. These are heuristic access tests,
ignoring collisions on approach and ignoring future utility.

Fit ridge in folds excluding test teams, maps and tournaments. Tree is
a compact boosted direct baseline. Fire mixes two conditional models,
weighted by predicted firing and silence. Touch factors generic contact
and specific link. Gate multiplies direct link risk by conditional risks
trained on link cases only. Double and Hybrid replace direct link risk
with Touch and Fire estimates respectively. No outcome selects a test
row. Joint Brier uses survive, lost, back, other link, unlinked and no
contact. Cap linked components at predicted link mass and unlinked at
remaining mass. Signed score is MSE for survive minus lost.

First evaluates one row per round at earliest eligible blind decision,
maximizing Path link within time. Alerts choose earliest blind threshold
crossing then maximum score, A hits B forecast. Lead is median seconds
to outcome on hits. Half and Second count hits beyond 32 and 64 ticks.
Early requires both fire and exchange after 32. Positive score gains
favor the model. Intervals resample series with fixed fits.

Opening compares currently blocked helpers whose corridor becomes
accessible in projection after 16 ticks with those still blocked.
Require a scheduled sample and count death or round end as no opening.
Match distinct rounds within series, map, side, readiness and last
contact availability, greedily on range, speed, HP, aim and static risk.
Opened16 measures actual later position against the same fixed samples.
No future rival information defines the corridor. Residual removes the
static link forecast. Net is survive minus lost. Matched comparisons are
descriptive, with exploratory cuts and residual imbalance.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from beechview16 import enrich, sample
from cedarview16 import first
from exactbridge16 import partners
from history16 import OUT
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, unit


def paths(d, t, a):
    """Static line access to three depths across plausible last directions."""
    path = OUT / "cedarviewlink-rays-local.npz"
    if path.exists():
        with np.load(path) as f:
            for name in ("e", "i", "aim", "marker", "clock"):
                np.testing.assert_array_equal(f[name], t[name])
            return f["lanes"], f["err"]
    z = read()
    poses = z["x"][t["e"][:, None], z["off"].searchsorted(t["age"][:, None] - [0, 8, 16]), t["i"][:, None]]
    now, prev, old = [eye(v) for v in poses.transpose(1, 0, 2)]
    heading = gaze(poses[:, 0])
    peer = np.where(a == np.roll(a, -1), np.arange(len(a)) + 1, np.searchsorted(a, a))
    step = now - prev
    lag = prev - old
    step[:, 2] = 0
    lag[:, 2] = 0
    start = np.stack(
        [
            now,
            now + 2 * step,
            now + 4 * step,
            now - 2 * step,
            now - 4 * step,
            now + 2 * lag,
            now + 4 * lag,
            now + 2 * step[peer],
            now + 4 * step[peer],
        ],
        1,
    )
    direction = unit(t["aim"] - t["marker"])
    side = unit(np.c_[-direction[:, 1], direction[:, 0], np.zeros(len(a))])
    angles = np.deg2rad([-12, 0, 12, 78, 90, 102])
    beam = direction[:, None] * np.cos(angles)[None, :, None] + side[:, None] * np.sin(angles)[None, :, None]
    radius = np.linalg.norm(t["aim"] - t["marker"], axis=1).clip(180, 1500)
    goal = (
        t["marker"][:, None, None, :]
        + beam[:, :, None] * radius[:, None, None, None] * np.asarray([0.5, 1, 1.5])[None, None, :, None]
    )
    end = goal.reshape(len(a), 18, 3)
    lanes = np.zeros((len(a), 9, 18), bool)
    for name, k in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for idx in np.array_split(k, 1 + len(k) // 600):
            dest = end[idx].reshape(-1, 3)
            ok = clear(scene, np.repeat(t["marker"][idx], 18, 0), dest).reshape(-1, 18)
            for b in range(9):
                lanes[idx, b] = ok & clear(scene, np.repeat(start[idx, b], 18, 0), dest).reshape(-1, 18)
        del mesh, scene, tri
    err = angle(np.repeat(heading, 18, 0), (end - now[:, None]).reshape(-1, 3)).reshape(-1, 18)
    np.savez_compressed(path, lanes=lanes, err=err, **{name: t[name] for name in ("e", "i", "aim", "marker", "clock")})
    return lanes, err


def cones(d, t, a, m, forms):
    lanes, err = paths(d, t, a)
    chunks = [m]

    def add(name, ref, x):
        k = sum(b.shape[1] for b in chunks)
        forms[name] = np.r_[forms[ref], k : k + x.shape[1]]
        chunks.append(x)

    def access(b, q):
        take = slice(q, q + 9)
        visible = lanes[:, b, take]
        mass = visible.mean(1)
        aim = (np.exp(-err[:, take] / 14) * visible).max(1)
        change = mass - lanes[:, 0, take].mean(1)
        return np.c_[
            mass,
            aim,
            visible.any(1),
            change,
            change * t["ready"],
            mass * t["known"],
            aim * t["ready"],
            mass * t["support"],
        ]

    for key, q in (("static", 0), ("turned", 9)):
        add(key, "p", access(0, q))
    for key, ref, b, q in (
        ("path", "static", 1, 0),
        ("reverse_path", "static", 3, 0),
        ("lag_path", "static", 5, 0),
        ("wrong_path", "static", 7, 0),
        ("rotate", "turned", 1, 9),
    ):
        add(key, ref, np.c_[access(b, q), access(b + 1, q)])
    t["arc"] = lanes[:, 0, :9].mean(1)
    t["arc16"] = lanes[:, 1, :9].mean(1)
    t["arc32"] = lanes[:, 2, :9].mean(1)
    t["opening"] = (t["arc"] == 0) & (t["arc16"] > 0)
    return np.column_stack(chunks), forms


def conditional(d, r, m, forms, y, mask, keys):
    """Ridge fitted only on branch members in training, applied to all."""
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_inverse=True, return_index=True)
    blocks = [np.flatnonzero((g == j) & mask) for j in range(len(ix))]
    gram = np.stack([m[k].T @ m[k] for k in blocks])
    b = np.stack([m[k].T @ y[k] for k in blocks])
    out = {name: np.zeros(y.shape) for name in keys}
    for tr, te in partners(d, r[ix], 0, "both", True):
        cov = gram[tr].sum(0)
        goal = b[tr].sum(0)
        k = np.flatnonzero(te[g])
        for name, mat in out.items():
            if name == "freq":
                mat[k] = y[tr[g] & mask].mean(0)
                continue
            c = forms[name]
            penalty = np.eye(len(c)) * 30
            penalty[0, 0] = 0
            coef = np.linalg.solve(cov[np.ix_(c, c)] + penalty, goal[c])
            mat[k] = (m[np.ix_(k, c)] @ coef).clip(0, 1)
    return out


def nonlinear(d, t, y):
    """Compact boosted direct alternative; no predicted intermediates."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    keys = (
        "known",
        "ready",
        "step24",
        "gun24",
        "loud",
        "steps",
        "speed",
        "turn",
        "gain",
        "error",
        "gap",
        "hp",
        "support",
        "spacing",
        "allies",
        "foes",
        "active",
        "quiet",
        "seen",
        "prev_seen",
        "shared",
        "same",
        "flash",
        "wall",
        "forward",
        "arc",
        "arc16",
        "arc32",
    )
    x = np.column_stack([t[k] for k in keys])
    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_inverse=True, return_index=True)
    out = {}
    folds = list(partners(d, r[ix], 0, "both", True))
    for label in ("link", "survive", "lost"):
        score = np.zeros(len(r))
        for tr, te in folds:
            model = HistGradientBoostingClassifier(
                max_iter=36,
                max_leaf_nodes=7,
                max_bins=32,
                l2_regularization=5,
                min_samples_leaf=80,
                early_stopping=False,
                random_state=16,
            )
            model.fit(x[tr[g]], y[label][tr[g]])
            score[te[g]] = model.predict_proba(x[te[g]])[:, 1]
        print(label, np.mean((score - y[label]) ** 2), flush=True)
        out[label] = score
    return out


def solve():
    d, a, t, m, forms, h, xyz, _ = sample()
    m, forms = enrich(a, t, m, forms, h, xyz)
    m, forms = cones(d, t, a, m, forms)
    delay = np.minimum(t["answer"], t["from_killer"])
    t["delay"] = delay
    link = delay < 999
    survives = t["trade"] & ~t["dead"]
    assert not (t["trade"] & ~link).any()
    y = dict(
        link=link,
        unlinked=t["contact"] & ~link,
        bystander=~t["contact"],
        survive=survives,
        lost=link & t["dead"] & ~t["trade"],
        back=t["trade"] & t["dead"],
        ahead=link & (delay > 32) & (t["fire"] > 16) & (t["exchange"] > 16),
        silent_loss=link & t["dead"] & ~t["engaged"],
        first_hit=t["answer"] < t["from_killer"],
        engaged=t["engaged"],
        contact=t["contact"],
        won=t["won"],
    )
    t.update(y)
    values = np.column_stack(list(y.values())).astype(float)
    raw = fit(d, t["r"], m, values, forms)

    def split(x):
        return dict(zip(y, x.T, strict=True))

    p = {key: split(v) for key, v in raw.items()}
    flags = ("path",)

    def estimate(mask, keys=flags):
        return conditional(d, t["r"], m, forms, values, mask, keys)

    shoot = estimate(t["engaged"])["path"]
    silent = estimate(~t["engaged"])["path"]
    fire = p["path"]["engaged"][:, None]
    p["fire"] = split(fire * shoot + (1 - fire) * silent)
    conditional_contact = estimate(t["contact"])["path"]
    subkeys = ("link", "unlinked", "survive", "lost", "back", "ahead", "silent_loss", "first_hit")

    def restrict(x, targets):
        return {k: v for k, v in split(x).items() if k in targets}

    p["touch"] = restrict(conditional_contact * p["path"]["contact"][:, None], subkeys)
    within = estimate(link, ("path", "kit", "freq", "pool", "wrong_sound"))
    for name, v in within.items():
        key = "gate" if name == "path" else "gate_" + name
        p[key] = restrict(v * p["path"]["link"][:, None], subkeys[2:])
    p["double"] = restrict(within["path"] * p["touch"]["link"][:, None], subkeys[2:])
    p["hybrid"] = restrict(within["path"] * p["fire"]["link"][:, None], subkeys[2:])
    p["hybrid"].update(link=p["fire"]["link"], unlinked=p["fire"]["unlinked"])
    p["given"] = restrict(within["path"], subkeys[2:])
    p["tree"] = nonlinear(d, t, y)
    for name in ("kit", "p", "path", "gate", "fire", "double", "touch", "given", "tree", "hybrid"):
        for k, v in p[name].items():
            t[name + "_" + k] = v
    return d, t, y, p


def tests(d, t, y, p, rows):
    scope = t["blind"]
    u = np.flatnonzero(scope)
    first_ix = u[first(t["r"][u], t["clock"][u], p["path"]["link"][u])]
    for name, k in dict(blind=u, first=first_ix, all=np.arange(len(scope))).items():
        boot = bootstrap(d, t["r"][k])
        for model, ref in [
            ("path", "kit"),
            ("path", "p"),
            ("path", "static"),
            ("path", "rotate"),
            ("path", "reverse_path"),
            ("path", "lag_path"),
            ("path", "wrong_path"),
            ("p", "wrong_sound"),
            ("latest", "stale_sound"),
            ("gun", "pool"),
            ("step", "pool"),
            ("support", "forward"),
            ("touch", "path"),
            ("fire", "path"),
            ("touch", "fire"),
            ("gate", "path"),
            ("double", "gate"),
            ("double", "fire"),
            ("double", "touch"),
            ("double", "path"),
            ("gate", "gate_kit"),
            ("gate", "gate_freq"),
            ("gate", "gate_pool"),
            ("gate", "gate_wrong_sound"),
            ("tree", "path"),
            ("tree", "touch"),
            ("tree", "double"),
            ("hybrid", "double"),
            ("hybrid", "fire"),
        ]:
            if model not in p:
                continue
            for key in ("link", "unlinked", "survive", "lost", "ahead", "silent_loss", "won"):
                if key not in p[model] or key not in p[ref]:
                    continue
                if key == "won" and model not in ("path", "p"):
                    continue
                if name == "all" and key not in ("link", "survive", "lost"):
                    continue
                if name == "first" and key not in ("link", "survive", "lost", "ahead"):
                    continue
                a = (p[model][key][k] - y[key][k]) ** 2
                b = (p[ref][key][k] - y[key][k]) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=name,
                        model=model,
                        ref=ref,
                        label=key,
                        n=len(k),
                        rate=y[key][k].mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )

        # Use one coherent distribution per role. Separate generic
        # contact and linked HP, then distinguish the terminal states.
        def vector(model):
            danger = np.column_stack([model[label] for label in ("survive", "lost", "back")]).astype(float)
            link = model["link"].astype(float)
            danger *= np.minimum(1, link / np.maximum(1e-12, danger.sum(1)))[:, None]
            free = np.minimum(1 - link, model["unlinked"])
            vec = np.c_[danger, link - danger.sum(1), free, 1 - link - free]
            assert vec.min() > -1e-9
            return vec

        target = vector(y)

        def losses(model, target=target):
            v = vector(model) - target
            return dict(joint=(v * v).sum(1), signed=(v[:, 0] - v[:, 1]) ** 2)

        values = losses({**p["touch"], **p["double"]})
        for ref in ("kit", "path", "fire", "touch", "gate", "hybrid"):
            alt = losses({**p["path"], **p[ref]})
            for label, z in values.items():
                rows.append(
                    dict(
                        test="score",
                        scope=name,
                        model="double",
                        ref=ref,
                        label=label,
                        n=len(k),
                        a=z[k].mean(),
                        b=alt[label][k].mean(),
                        **boot(alt[label][k] - z[k]),
                    )
                )


def alerts(d, t, y, p, rows):
    for label, thresholds, delay in [
        ("link", [0.3, 0.4, 0.5], "delay"),
        ("ahead", [0.2, 0.3], "delay"),
        ("survive", [0.2], "wait"),
        ("lost", [0.15], "selfdeath"),
        ("unlinked", [0.15], "exchange"),
    ]:
        for name in ("p", "path", "touch", "double", "fire", "tree"):
            if name not in p or label not in p[name]:
                continue
            score = p[name][label]
            for cut in thresholds:
                ix = np.flatnonzero(t["blind"] & (score >= cut))
                if not len(ix):
                    continue
                k = ix[first(t["r"][ix], t["clock"][ix], score[ix])]
                obs = y[label][k]
                hit = k[obs]
                lag = t[delay][hit]
                rows.append(
                    dict(
                        test="alert",
                        scope="blind",
                        label=label,
                        model=name,
                        cut=cut,
                        n=len(k),
                        a=len(hit),
                        b=score[k].mean(),
                        rate=obs.mean(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        half=(lag > 32).sum(),
                        second=(lag > 64).sum(),
                        early=(np.minimum(t["fire"][hit], t["exchange"][hit]) > 32).sum(),
                        unlinked=t["unlinked"][k].sum(),
                        bystander=t["bystander"][k].sum(),
                        survive=t["survive"][k].sum(),
                        lost=t["lost"][k].sum(),
                        won=t["won"][k].mean(),
                        **bootstrap(d, t["r"][k])(obs - score[k]),
                    )
                )


def audit(d, t, y, p, rows):
    symptoms = dict(
        all=t["blind"],
        shot=t["engaged"],
        quiet=~t["engaged"],
        link=t["link"],
        unlinked=t["unlinked"],
        bystander=t["bystander"],
        lost=t["lost"],
        back=t["back"],
        survive=t["survive"],
        other_link=t["link"] & ~(t["lost"] | t["back"] | t["survive"]),
        silent_loss=t["silent_loss"],
        opening=t["opening"],
        closed=(t["arc"] == 0) & ~t["opening"],
    )
    for name, flag in symptoms.items():
        k = np.flatnonzero(flag & t["blind"])
        boot = bootstrap(d, t["r"][k])
        base = p["kit"]["won"][k]
        rows.append(
            dict(
                test="outcome",
                scope="blind",
                label=name,
                n=len(k),
                a=t["won"][k].mean(),
                b=base.mean(),
                rate=t["link"][k].mean(),
                survive=t["survive"][k].sum(),
                lost=t["lost"][k].sum(),
                unlinked=t["unlinked"][k].sum(),
                bystander=t["bystander"][k].sum(),
                **boot(t["won"][k] - base),
            )
        )


def follow(d, t):
    """Future geometry for diagnostic outcomes only, after all fits."""
    z = read()
    at = t["age"] + 16
    eligible = t["blind"] & (at <= 64) & (t["arc"] == 0)
    i = np.flatnonzero(eligible)
    e = t["e"][i]
    pose = z["x"][e, z["off"].searchsorted(at[i]), t["i"][i]]
    live = (pose[:, 5] > 0) & (z["remaining"][e] > at[i])
    marker = t["marker"][i]
    direction = unit(t["aim"][i] - marker)
    side = unit(np.c_[-direction[:, 1], direction[:, 0], np.zeros(len(i))])
    angles = np.deg2rad([-12, 0, 12])
    beam = direction[:, None] * np.cos(angles)[None, :, None] + side[:, None] * np.sin(angles)[None, :, None]
    radius = np.linalg.norm(t["aim"][i] - marker, axis=1).clip(180, 1500)
    goal = (
        marker[:, None, None, :]
        + beam[:, :, None] * radius[:, None, None, None] * np.asarray([0.5, 1, 1.5])[None, None, :, None]
    )
    end = goal.reshape(len(i), 9, 3)
    opened = np.zeros(len(i), bool)
    for name, k in d.iloc[t["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        dest = end[k].reshape(-1, 3)
        ok = clear(scene, np.repeat(marker[k], 9, 0), dest)
        lanes = clear(scene, np.repeat(eye(pose[k]), 9, 0), dest)
        opened[k] = (ok & lanes).reshape(-1, 9).any(1) & live[k]
        del mesh, scene, tri
    made = np.zeros(len(t["r"]), bool)
    made[i] = opened
    return eligible, made


def matches(d, t, p, rows):
    """One-to-one matching on information available at the cutoff."""
    eligible, made = follow(d, t)
    t["opened16"] = made
    t["tested16"] = eligible
    group = d.groupby(["series", "map"]).ngroup().to_numpy()[t["r"]]
    code = (group * 2 + (t["i"] < 5)) * 2 + t["known"]
    code = code * 2 + t["ready"]
    active = np.flatnonzero(eligible & t["opening"])
    closed = np.flatnonzero(eligible & ~t["opening"])
    left, right = np.where(code[active, None] == code[closed])
    a, b = active[left], closed[right]
    keep = t["r"][a] != t["r"][b]
    a, b = a[keep], b[keep]
    m = np.column_stack([t["gap"] / 250, t["speed"] / 120, t["error"] / 50, t["hp"] / 50, p["static"]["link"] / 0.15])
    dist = np.linalg.norm(m[a] - m[b], axis=1)
    used = set()
    pairs = []
    for j in np.argsort(dist, kind="stable"):
        if dist[j] > 2:
            break
        left_round, r = t["r"][a[j]], t["r"][b[j]]
        if left_round in used or r in used:
            continue
        pairs.append(j)
        used.update((left_round, r))
    lanes = np.load(OUT / "cedarviewlink-rays-local.npz")["lanes"]
    for scope, x, z in (
        ("pairs", a[pairs], b[pairs]),
        ("tight", a[pairs][dist[pairs] < 1.25], b[pairs][dist[pairs] < 1.25]),
    ):
        if len(x) < 10:
            continue
        boot = bootstrap(d, t["r"][x])
        fields = {
            k: t[k]
            for k in (
                "gap",
                "speed",
                "error",
                "opened16",
                "link",
                "survive",
                "lost",
                "won",
                "ahead",
                "engaged",
                "step24",
                "gun24",
            )
        }
        fields.update(
            stale=lanes[:, 5, :9].any(1),
            residual=t["link"] - p["static"]["link"],
            net=t["survive"].astype(float) - t["lost"],
        )
        for label, val in fields.items():
            rows.append(
                dict(
                    test="opening",
                    scope=scope,
                    label=label,
                    n=len(x),
                    a=val[x].mean(),
                    b=val[z].mean(),
                    **boot(val[x].astype(float) - val[z]),
                )
            )


def main():
    d, t, y, p = solve()
    rows = []
    tests(d, t, y, p, rows)
    alerts(d, t, y, p, rows)
    audit(d, t, y, p, rows)
    matches(d, t, p, rows)
    np.savez_compressed(OUT / "cedarviewlink-local.npz", **t)
    pd.DataFrame(rows).to_csv(OUT / "cedarviewlink.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
