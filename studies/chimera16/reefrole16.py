"""Which exposed teammate trades, falls again or survives? Development only.

At each preplant pause and for every possible first opposing gun kill in
the next five seconds, lock the victim's living teammate most exposed to
that shooter by covetail's readiness, aim and projected-line score.
Trade means that helper kills the shooter by gun in the two seconds AFTER
the first kill. Repeat means the shooter kills the helper by gun then.
Intervening deaths allowed. Other loss includes a helper death before
the opening, or to another player or cause. Alive is surviving without
trading. Successful trades take precedence even if later killed.
The fifth category at a pause is no gun opening or no living helper.
First ties use volleygrid's stable first order for pause labels only.

Pause forecasts sum over all 50 held first pairs and four predicted time
bins from reticledir and triggerjoint. After the actual unique first kill
and half a second later, score the locked pair only while both are alive
and the round has not ended. Each landmark refits every control on the
same at-risk training cases. Old is frozen geometry with only elapsed
time and the first two names updated. Cue models use events through
the specified tick only. Frozen carries the opening signals to +32
on that landmark's own training and scoring rows. Wrong substitutes
the next most exposed available teammate's events for helper events,
falling back to the actual helper when unavailable. Misfire keeps both
health estimates but rotates discharge cues. Audio adds reported
footsteps to gunfire and HP. Named sums the 50 plausible opening pairs
to score ten named trade and ten repeat outcomes plus a residual class. Round endings after the landmark are retained.
Recorded events do not establish awareness or intention.

Each forecast scores a fixed two-second deadline from the opening,
including across the next pause. Scores sum categorical squared errors.
Calls select the largest named role probability. Either combines the
two resolutions for each helper. Early means a correct call at least
one second before resolution. Top K is a matched-volume ranking audit,
not a live threshold. Direction conditions retrospectively on a trade or
repeat. Hot requires opening and ally exposure >=.10. Clean excludes
damage taken by either tracked player since the pause. Quiet excludes
helper gunfire in the last 32 ticks. Noduel excludes damage between the
two since the pause. Separate requires a distinct proxy ally.
After looking at strict overconfidence, soft moves the event logits
20 percent toward the outer training class prior. Ratio uses HP to
set direction within the original pair mass. Balanced combines both
changes. These are exploratory. Series bootstrap intervals hold forecasts fixed. Repeated clocks and
overlapping development splits are not independent replications.
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from covetail16 import exposure
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from tidetail16 import intervals
from triggergrid16 import bins
from volleyfirst16 import folds
from volleygrid16 import read

SPLITS = ("strict", "maps", "teams", "extra")
AGE = np.eye(4)
STAGES = (0, 32)


def path(split):
    return OUT / f"reefrole-{split}-local.npz"


def setup(h, r):
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        valid = f["valid"]
        x = f["state"]
        cues = f["cue"]
        lane = np.maximum(f["forward"][:, :, 0], f["side"][:, :, :2].max(2))
    n = len(r)
    ix = np.arange(n)[:, None]
    risk = exposure(x, lane, valid)
    five = risk.reshape(n, 10, 5)
    candidates = valid.reshape(n, 10, 5)[:, I] & (np.arange(5) != J[:, None] % 5)
    ranked = np.where(candidates, five[:, I], -1)
    best = ranked.argmax(2)
    able = valid & candidates.any(2)
    helper = best + 5 * (J // 5)
    primary = 5 * I + best
    secondary = 5 * helper + I % 5
    safety = np.where(candidates & (np.arange(5) != best[:, :, None]), five[:, I], -1)
    alt = np.where(candidates.sum(2) > 1, safety.argmax(2) + 5 * (J // 5), helper)
    # Cutoff team pressure. Remove the first victim and the helper from
    # the surviving opponents who could engage the first shooter.
    live = h[r, -1, :, 5] > 0
    hp = h[r, -1, :, 5]
    assert not (able & (helper == J)).any()
    pos = h[r, -1, :, :3]
    near = np.exp(-np.linalg.norm(pos[ix, helper] - pos[:, J], axis=2) / 600)

    def stack(*a):
        return np.stack(np.broadcast_arrays(*a), axis=2).astype("f")

    def other_threat(player, exclude):
        view = risk[:, np.arange(5) * 5 + np.arange(10)[:, None] % 5 + 25 * (np.arange(10)[:, None] < 5)]
        incoming = view[ix, player]
        others = incoming * (np.arange(5) != exclude[..., None] % 5)
        return others.max(2), others.sum(2)

    count = live.reshape(n, 2, 5).sum(2)
    own = count[:, I // 5]
    enemy = count[:, J // 5]
    wounded = h[r, -1, :, 5] / 100
    attack = risk[ix, primary]
    reply = risk[ix, secondary]
    active = stack(
        I < 5,
        own / 5,
        enemy / 5,
        wounded[:, I],
        wounded[ix, helper],
        wounded[:, J],
        near,
        x[ix, primary, 0],
        x[:, :, 0],
        x[:, :, 16],
        x[ix, secondary, 16],
        x[:, :, 20],
        x[ix, secondary, 20],
        x[:, :, 21],
    )
    state = stack(
        attack * 2,
        reply * 2,
        risk * 2,
        lane[ix, primary],
        lane[ix, secondary],
        x[ix, primary, 2],
        x[ix, secondary, 2],
        x[ix, primary, 9],
        x[ix, secondary, 9],
        x[:, :, 9],
        x[:, :, 2],
        x[ix, primary, 24],
        x[ix, secondary, 24],
        x[ix, primary, 22],
        x[ix, secondary, 22],
        cues[ix, primary, 0],
        cues[ix, secondary, 0],
        cues[ix, primary, 4],
        cues[ix, secondary, 4],
    )
    # Other victim-side allies able to contest the shooter.
    src = 5 * (np.arange(5) + 5 * (J[:, None] // 5)) + I[:, None] % 5
    support = (candidates & (np.arange(5) != best[:, :, None])) * risk[:, src]
    rivals = stack(
        support.max(2),
        support.sum(2),
        *other_threat(helper, I),
        np.maximum(0, safety.max(2)),
        np.maximum(0, safety).sum(2),
    )
    x0 = np.dstack([active, state, rivals * 2])
    return dict(active=active, full=x0, helper=helper, alt=alt, hp=hp, able=able, attack=attack, opening=risk)


def landmarks(d, g, z):
    r, k = g["r"], g["k"]
    rows = np.arange(len(r))
    first = (k >= 0) & z["able"][rows, k]
    s = I[k]
    v = J[k]
    h = z["helper"][rows, k]
    alt = z["alt"][rows, k]
    key = d.assign(unit=np.arange(len(d))).groupby(["series", "demo", "round"]).unit.transform("min").to_numpy()
    pause = np.zeros(len(d), int)
    end = pause.copy()
    for name, u in d.groupby(d.series.astype(str) + "_" + d.demo).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
        t = bounds[d["round"].to_numpy()[u] - 1]
        pause[u] = t[:, 0] + d.seconds.to_numpy()[u] * 64
        end[u] = t[:, 1]
    base = pause[r]
    clock = base + g["lead"]
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    # Rounds are disjoint because absolute time is keyed by round as well.
    stamp = events[:, 0].astype(np.int64) * 10000000 + events[:, 1]
    assert (np.diff(stamp) >= 0).all()
    start = key[r].astype(np.int64) * 10000000 + clock
    lo = np.searchsorted(stamp, start - 320)
    hi = np.searchsorted(stamp, start + 129)
    num = (hi - lo) * first
    a = np.repeat(rows, num)
    e = np.arange(len(a)) - np.repeat(np.cumsum(num) - num, num) + lo[a]
    _, tick, i, j, gun, kind, damage = events[e].T
    assert (events[e, 0] == key[r[a]]).all()
    dt = tick - clock[a]
    killed = kind == 1
    direct = killed & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    match = direct & (dt == 0) & (i == s[a]) & (j == v[a])
    np.testing.assert_array_equal(np.bincount(a[match], minlength=len(r)) > 0, first)

    def anyrow(mask):
        return np.bincount(a[mask], minlength=len(r)) > 0

    trade = anyrow(direct & (dt > 0) & (i == h[a]) & (j == s[a]))
    repeat = anyrow(direct & (dt > 0) & (i == s[a]) & (j == h[a]))
    assert not (trade & repeat).any()
    other = anyrow(killed & (j == h[a]) & (tick > base[a]))
    assert not (repeat & ~other).any()
    target = np.select([~first, trade, repeat, other], [4, 0, 1, 2], default=3)

    # Score reaction lead only after the choices have been fixed.
    decisive = direct & (dt > 0) & (((i == h[a]) & (j == s[a])) | ((i == s[a]) & (j == h[a])))
    lead = np.full(len(r), -1)
    lead[a[decisive]] = dt[decisive]
    np.testing.assert_array_equal(lead > 0, trade | repeat)
    hit = (kind == 0) & (gun == 1)
    shot = (kind == 2) & (gun == 1)
    foot = kind == 3
    ages = bins(g).clip(max=3)
    static = z["full"][rows, k]
    hot = (z["attack"][rows, k] >= 0.1) & (z["opening"][rows, k] >= 0.1) & first
    links = {}
    for cut in STAGES:
        known = (dt <= cut) & (tick > base[a])

        def accum(mask, amount=None, a=a):
            return np.bincount(a[mask], weights=None if amount is None else amount[mask], minlength=len(r))

        def dead(person, known=known):
            return anyrow(known & killed & (j == person[a]))

        valid = first & (clock + cut < end[r]) & ~dead(s) & ~dead(h) & (g["lead"] != g["time"])
        # If another exposed ally is unavailable, leave the assignment unchanged.
        proxy = np.where(dead(alt), h, alt)
        old = np.column_stack([static, AGE[ages]])
        compact = np.column_stack([z["active"][rows, k], AGE[ages]])
        damage_since = known & (kind == 0)
        recent = (dt >= cut - 31) & (dt <= cut)
        early = (dt >= -31) & (dt <= 0)
        interaction = anyrow(damage_since & (((i == s[a]) & (j == h[a])) | ((i == h[a]) & (j == s[a]))))
        before = anyrow(damage_since & ((j == s[a]) | (j == h[a])))
        acted = anyrow(recent & shot & (i == h[a]))

        def current(person, recent=recent, early=early, damage_since=damage_since, known=known, cut=cut):
            block = []
            for actor, other in ((s, person), (person, s)):
                dealt = i == actor[a]
                taken = j == actor[a]
                direct_hit = hit & dealt & (j == other[a])
                lost = accum(taken & damage_since, damage)
                health = (z["hp"][rows, actor] - lost).clip(0, 100) / 100
                block.append(
                    np.column_stack(
                        [
                            health,
                            lost.clip(0, 100) / 100,
                            anyrow(recent & shot & dealt),
                            (accum(recent & shot & dealt) / 4).clip(0, 1.5),
                            anyrow(recent & foot & dealt),
                            anyrow(recent & dealt & hit),
                            anyrow(recent & taken & hit),
                            anyrow(recent & direct_hit),
                            anyrow(early & shot & dealt),
                            anyrow(early & direct_hit),
                            anyrow((dt > 0) & known & shot & dealt),
                            anyrow((dt > 0) & known & direct_hit),
                        ]
                    )
                )
            users = (i >= 0) & (i != s[a]) & (i != person[a]) & (i != v[a])
            extra = []
            for same in (True, False):
                team = users & ((i // 5 == s[a] // 5) == same)
                extra += [
                    anyrow(team & recent & shot),
                    anyrow(team & recent & foot),
                    anyrow(team & recent & hit & ((j == s[a]) | (j == person[a]))),
                ]
            return np.column_stack([*block, *extra])

        event = current(h)
        wrong = current(proxy)
        shooter = np.column_stack([old, event[:, :12]])
        health = np.column_stack([old, event[:, [0, 1, 12, 13]]])
        full = np.column_stack([old, event])
        identity = np.column_stack([old, wrong])
        sound = np.column_stack([health, event[:, [2, 3, 4, 8, 10, 14, 15, 16, 20, 22, 24, 25, 27, 28]]])
        shotcols = [2, 3, 8, 10, 14, 15, 20, 22, 24, 27]
        fire = np.column_stack([health, event[:, shotcols]])
        misfire = np.column_stack([health, wrong[:, shotcols]])
        links[cut] = dict(
            swapped=misfire,
            use=valid,
            clean=~before,
            quiet=~acted,
            separate=proxy != h,
            noduel=~interaction,
            x=dict(
                compact=compact, old=old, hp=health, shooter=shooter, fire=fire, audio=sound, wrong=identity, full=full
            ),
        )
        links[cut]["x"]["frozen"] = links[0]["x"]["full"]
    return dict(
        first=first,
        h=h,
        lead=lead,
        y=target,
        ages=ages,
        hot=hot,
        links=links,
        stale=static,
        short=z["active"][rows, k],
        r=r,
    )


def first_mass(split, r):
    with np.load(OUT / f"reticledir-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        first = f["support"][:, :50]
    with np.load(OUT / f"triggerjoint-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        time = (f["time"] / f["timed"][:, None, :50].clip(min=1e-50)).transpose(0, 2, 1)
        np.testing.assert_allclose(time.sum(2)[first > 0], 1, atol=1e-7)
    return first, time


def fit(x, y, train):
    f = LogisticRegression(C=0.15, solver="lbfgs", max_iter=128, tol=1e-5)
    xx = x[train]
    mean = xx.mean(0)
    scale = xx.std(0).clip(0.35)
    with warnings.catch_warnings():
        # C supports the earlier scikit-learn versions in other study environments.
        warnings.filterwarnings("ignore", message=".*C.*deprecated", category=FutureWarning)
        f.fit((xx - mean) / scale, y[train])
    np.testing.assert_array_equal(f.classes_, np.arange(4))
    assert f.n_iter_.max() < 128
    beta = f.coef_.T / scale[:, None]
    return beta, f.intercept_ - mean @ beta


def prospective(split, use, groups, t, z):
    n = len(use)
    y = t["y"]
    first, time = first_mass(split, t["r"][use])
    first = first * z["able"][use]
    eligible = first.sum(1)
    positive = eligible > 0
    v = np.cumsum(use) - 1
    probs = {k: np.zeros((use.sum(), 5)) for k in ("constant", "compact", "old", "reverse", "flat")}
    named = {k: np.zeros((use.sum(), 10, 2)) for k in probs}
    seen = np.zeros(n, int)
    for a, b in groups:
        assert not np.any(a & b)
        seen[b] += 1
        train = a & t["first"]
        loc = v[b]
        freq = np.bincount(y[train], minlength=4) / train.sum()
        probs["constant"][loc, :4] = eligible[loc, None] * freq

        def allocate(name, matrix, loc=loc, b=b):
            np.add.at(named[name], (loc[:, None], z["helper"][b]), matrix[:, :, :2])

        allocate("constant", first[loc, :, None] * freq)
        for name, attr, field in (("compact", "short", "active"), ("old", "stale", "full"), ("flat", "stale", "full")):
            timed = name != "flat"
            x = t[attr]
            if timed:
                x = np.column_stack([x, AGE[t["ages"]]])
            beta, intercept = fit(x, y, train)
            q = z[field][b]
            if not timed:
                mass = softmax(q @ beta + intercept, axis=2)
                allocate(name, first[loc, :, None] * mass)
                probs[name][loc, :4] = (first[loc, :, None] * mass).sum(1)
                continue
            score = q @ beta[:-4] + intercept
            for m in range(4):
                dist = softmax(score + beta[-4 + m], axis=2)
                allocate(name, (time[loc, :, m] * first[loc])[:, :, None] * dist)
                probs[name][loc, :4] += np.einsum("nk,nkd->nd", time[loc, :, m] * first[loc], dist)
                if name == "old":
                    allocate("reverse", (time[loc, :, 3 - m] * first[loc])[:, :, None] * dist)
                    probs["reverse"][loc, :4] += np.einsum("nk,nkd->nd", time[loc, :, 3 - m] * first[loc], dist)
    np.testing.assert_array_equal(seen, use.astype(int))
    for p in probs.values():
        np.testing.assert_allclose(p[:, :4].sum(1), eligible, atol=1e-7)
        p[:, 4] = 1 - eligible
        assert np.isfinite(p).all() and p.min() > -1e-7
    print(split, "pause", positive.sum(), flush=True)
    for k, p in named.items():
        np.testing.assert_allclose(p.sum(1), probs[k][:, :2], atol=1e-8)
        probs["name_" + k] = np.c_[p.reshape(-1, 20), 1 - p.sum((1, 2))]
    return probs


def conditional(use, groups, t, cut):
    labels = t["y"]
    stage = t["links"][cut]
    valid = stage["use"]
    keep = use & valid
    loc = np.cumsum(keep) - 1
    probs = {k: np.zeros((keep.sum(), 4)) for k in stage["x"]}
    prior = np.zeros((keep.sum(), 4))
    for a, b in groups:
        train = a & valid
        test = b & valid
        if not test.any():
            continue
        prior[loc[test]] = np.bincount(labels[train], minlength=4) / train.sum()
        for key, x in stage["x"].items():
            if key == "frozen" and cut == 0:
                probs[key][loc[test]] = probs["full"][loc[test]]
                continue
            beta, offset = fit(x, labels, train)
            probs[key][loc[test]] = softmax(x[test] @ beta + offset, axis=1)
    for name in ["full", "wrong", "frozen"]:
        probs["soft" if name == "full" else "soft_" + name] = softmax(
            0.8 * np.log(probs[name]) + 0.2 * np.log(prior), axis=1
        )
    hp = probs["hp"][:, :2]
    for name, other in [("full", "ratio"), ("soft", "balanced")]:
        val = probs[name].copy()
        val[:, :2] = hp * (val[:, :2].sum(1) / hp.sum(1))[:, None]
        probs[other] = val
    for p in probs.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-7)
    data = {k: v[keep] for k, v in stage.items() if k not in ("x", "swapped")}
    return keep, {**data, **probs}


def build(split):
    d, h = development()[:2]
    g = read()
    r = g["r"]
    z = setup(h, r)
    t = landmarks(d, g, z)
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    result = {}

    def stash(key, keep, fields):
        for name, val in dict(
            r=r[keep],
            lead=t["lead"][keep] + (g["lead"][keep] if key == "pause" else -int(key)),
            h=t["h"][keep],
            y=t["y"][keep],
            hot=t["hot"][keep],
            **fields,
        ).items():
            result[f"{key}__{name}"] = val

    stash("pause", use, prospective(split, use, groups, t, z))
    for cut in STAGES:
        keep, fields = conditional(use, groups, t, cut)
        print(split, cut, keep.sum(), np.bincount(t["y"][keep]), flush=True)
        stash(str(cut), keep, fields)
    np.savez(path(split), **result)


def rotation(d):
    """Additional strict sensitivity only. Hold both HP traces fixed."""
    h = development()[1]
    g = read()
    r = g["r"]
    z = setup(h, r)
    t = landmarks(d, g, z)
    use, groups = folds(d, r, len(load_forecasts()[0]), "strict")
    result = {}
    for cut in STAGES:
        stage = t["links"][cut]
        valid = stage["use"]
        x = stage["swapped"]
        p = np.zeros((len(valid), 4))
        for a, b in groups:
            beta, offset = fit(x, t["y"], a & valid)
            p[b] = softmax(x[b] @ beta + offset, axis=1)
        np.testing.assert_allclose(p[valid].sum(1), 1, atol=1e-7)
        assert use.all()
        result[f"{cut}__misfire"] = p[valid]
    return result


def summary(d, split):
    with np.load(path(split)) as f:
        z = dict(f)
    if split == "strict":
        z.update(rotation(d))
    out = []
    for key in ("pause", "0", "32"):
        stage = {k.split("__")[1]: v for k, v in z.items() if k.startswith(key + "__")}
        y = stage["y"]
        lead = stage["lead"]
        frame = d.iloc[stage["r"]]
        n = len(y)
        row = np.arange(n)
        if key == "pause":
            models = ("constant", "compact", "old", "flat", "reverse")
            contrasts = [(m, "old") for m in models if m != "old"]
        else:
            models = ("compact", "old", "hp", "shooter", "fire", "audio", "wrong", "full")
            contrasts = [(m, "full") for m in models if m != "full"] + [
                ("compact", "old"),
                ("old", "hp"),
                ("hp", "fire"),
                ("fire", "audio"),
            ]
            if key == "32":
                models += ("frozen",)
                contrasts.extend([("frozen", "full"), ("soft_frozen", "soft")])
                models += ("soft_frozen",)
            if split == "strict":
                models += ("misfire",)
                contrasts.append(("misfire", "fire"))
            models += ("soft", "soft_wrong", "ratio", "balanced")
            contrasts.extend(
                [("full", "soft"), ("soft_wrong", "soft"), ("full", "ratio"), ("full", "balanced"), ("hp", "balanced")]
            )
        bank = {}
        contested = y < 2
        for name in models:
            p = stage[name]
            risk = p[:, :2].sum(1)
            fields = dict(
                role=1 + (p * p).sum(1) - 2 * p[row, y],
                nll=-np.log(p[row, y].clip(min=1e-15)),
                pair=(risk - contested) ** 2,
                trade=(p[:, 0] - (y == 0)) ** 2,
                repeat=(p[:, 1] - (y == 1)) ** 2,
                loss=(p[:, 2] - (y == 2)) ** 2,
                alive=(p[:, 3] - (y == 3)) ** 2,
                direction=(p[:, 0] / risk.clip(min=1e-14) - (y == 0)) ** 2,
            )
            if key == "pause":
                q = stage["name_" + name]
                actual = np.where(contested, stage["h"] * 2 + y, 20)
                fields["named"] = 1 + (q * q).sum(1) - 2 * q[row, actual]
                fields["name_log"] = -np.log(q[row, actual].clip(min=1e-15))
            bank[name] = fields

        def compare(mask, scope, comps, tasks, bank=bank, frame=frame, key=key):
            pairs = [(a, b, t) for a, b in comps for t in tasks]
            ref = np.column_stack([bank[a][t][mask] for a, b, t in pairs])
            val = np.column_stack([bank[b][t][mask] for a, b, t in pairs])
            count = len(val)
            w = np.full(count, 1 / count)
            fields = intervals(frame.iloc[mask], w, ref - val)
            fields.update(base=w @ ref, score=w @ val, gain=w @ (ref - val))
            for i, (a, b, t) in enumerate(pairs):
                out.append(
                    dict(
                        split=split,
                        landmark=key,
                        scope=scope,
                        n=count,
                        task=t,
                        ref=a,
                        model=b,
                        **{k: v[i] for k, v in fields.items()},
                    )
                )

        compare(y >= 0, "all", contrasts, [task for task in bank["old"] if task != "direction"])
        compare(contested, "resolved", contrasts, ["direction"])
        if split != "strict":
            continue
        if key != "pause":
            sub = [
                ("misfire", "fire"),
                ("full", "balanced"),
                ("old", "full"),
                ("wrong", "full"),
                ("hp", "fire"),
                ("fire", "audio"),
            ]
            if key == "32":
                sub.extend([("frozen", "full"), ("soft_frozen", "soft")])
            for subset in ["hot", "clean", "quiet", "separate", "noduel"]:
                compare(stage[subset], subset, sub, ["role", "pair", "trade", "repeat"])
        for name in models:
            p = stage[name]
            for j, scope in enumerate(["trade", "repeat", "loss", "alive"]):
                out.append(
                    dict(
                        split=split,
                        landmark=key,
                        scope=scope,
                        task="calibration",
                        model=name,
                        n=n,
                        positive=(y == j).sum(),
                        observed=(y == j).mean(),
                        forecast=p[:, j].mean(),
                    )
                )
            # Calls predict both role and named helper. Also assess any
            # trade or repeat for the selected helper with no direction call.
            if key == "pause":
                q = stage["name_" + name][:, :20]
                label = np.where(contested, stage["h"] * 2 + y, 20)
            else:
                q = p[:, :2]
                label = y
            for directional in (True, False):
                if directional:
                    forecast = q.max(1)
                    success = q.argmax(1) == label
                else:
                    ally = q.reshape(n, -1, 2).sum(2)
                    forecast = ally.max(1)
                    success = contested & (ally.argmax(1) == (label // 2))
                levels = [0.05, 0.1, 0.2] if key == "pause" else [0.15, 0.25, 0.35]
                masks = {f"at_{v:g}": forecast >= v for v in levels}
                for size in (100, 300):
                    top = np.argsort(-forecast, kind="stable")[:size]
                    masks[f"top_{size}"] = np.isin(row, top)
                for scope, mask in masks.items():
                    if not mask.any():
                        continue
                    hit = success & mask
                    out.append(
                        dict(
                            split=split,
                            landmark=key,
                            scope=scope,
                            n=mask.sum(),
                            task="call" if directional else "either",
                            model=name,
                            positive=hit.sum(),
                            observed=hit.sum() / mask.sum(),
                            forecast=forecast[mask].mean(),
                            false_calls=mask.sum() - hit.sum(),
                            early=(hit & (lead >= 64)).sum(),
                            median_lead=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                        )
                    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split:
        build(args.split)
        return
    if not args.score:
        for split in SPLITS:
            build(split)
    d = development()[0]
    df = pd.DataFrame([row for split in SPLITS for row in summary(d, split)])
    df.to_csv(OUT / "reefrole.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
