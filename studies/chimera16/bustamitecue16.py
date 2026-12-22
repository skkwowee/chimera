"""Bustamite. Who damages the shooter first after a post-kill miss?

Development-only spectator study. Schefferite Stride's 6,936 first missed
firearm reports by a living player 1..16 ticks after their own opposing
kill. Observe through the miss, then forecast the first incoming opposing
gun damage within 64 ticks or round end. Retain all occurrences without
requiring survival, another shot or future damage. Divide credit for a
same-tick tie. Scores are for source slots, never player identities across
rounds. No assumption about shooter intent or what anyone perceived.

For each eligible rival, Activity uses positions, camera angles in both
directions, equipment, HP and ages of shot, gun damage done and received.
Static adds head, torso and shoulder rays with and without smoke. Projected
adds smoke-adjusted rays after +16 and +32 ticks of linear movement from
the latest pose derived from a preceding observed stride. Freeze stance,
aim features and smoke. Reuse Stride's static wall stops. Ignore hull,
acceleration and dynamic obstructions. Actor or Rival moves only the
shooter or the opponents. Reverse negates displacement. Rotate cycles
the new visibility among the living opponents. Lag substitutes the
previous observed smoke-adjusted rays. Refit controls. Fixed changes only
the assignment inputs at test using the Projected fit. Aiming at a lane
does not guarantee a shot, detection or damage.

Conditional is a masked choice over current living opponents trained
and evaluated on damage cases. It cannot measure whether damage occurs.
Joint multiplies by a separately fitted damage probability using the
same design's aggregated inputs. Score all ten sources and no damage.
Zero the damage chance if no opponent remains. Shared uses Projected's
aggregate fit for all assignment models. Direct is one masked choice
including no damage, with Projected's rival and aggregate inputs.
Regularization is 10 for conditional choice, 120 for the binary
damage gate and 60 for the single-fit direct comparison. Shared
and Joint differ when controls change pooled visibility features.
Brier sums squared errors across outcomes. Error is one minus top-source
credit on observed hits. Uniform is equal prior over living opponents.

Forecast shooter death and shooter-side round victory by pricing every
branch from resources, a training-only hit indicator and the possible
source's features known at the clock. Average source features for training
ties and integrate all forecast branches at test. Unnamed omits source
features, using the same Projected injury probability. Raw uses resources
and the projected aggregate directly. Compare with hindsight source
labels only as an oracle. No causal interpretation.

Strict excludes both teams, event and map. Teams permits same map. Maps
excludes only map. First is the earliest qualified miss per round before
restricting to observed injuries. Multi requires two or more rivals.
Opening is at least one blocked line projected to open. Clear requires
some current smoke-adjusted opening. Positive loss differences favor
second design. Series intervals resample 10,000 times with forecasts
fixed and no correction for multiple comparisons. Calibration and alarms
show predicted then observed credit. Top-source probability bins use
cut points .10, .25, .50 and .75. Alarms take the highest named
probability on the first threshold crossing tick per round, with median
lead in seconds at 64 Hz on correct calls. Fresh restricts to currently
blocked clocks with a projected opening for some rival. The alert names
the highest-risk candidate, who may differ from that rival. Ties earn fractional credit
in scoring and any positive credit counts as a hit for alerts.
"""

import johannsenitecue16 as j
import numpy as np
import pandas as pd
import schefferitestride16 as s
from augitecue16 import choice
from johannsenitecue16 import development, e, g, k, m, p, position


def dataset(b):
    pooled = j.inputs(b)["paired"]
    r, t, u = b["r"], b["t"], b["actor"]
    x, past, enemy, start = s.poses(b)
    wall, can, prior, short, long, back, far, actor1, actor2, rival1, rival2 = s.rays(b, x, past, enemy, start)
    ids = np.arange(len(r))
    clock = k.events()
    at = (100 * r[:, None] + np.arange(10)[None, :]) * 10**7 + t[:, None]

    def lag(name):
        events = clock[name]
        i = np.searchsorted(events, at, side="right") - 1
        return np.where(i >= 0, at - events[np.maximum(i, 0)], 999).clip(0, 999)

    hist = np.stack([np.exp(-lag(name) / 12) for name in ("shot", "take", "give")], axis=2)
    pos, view = position(x[:, None], 0)
    vec = pos[:, None] - pos[:, :, None]
    vec[:, :, :, 2] -= 16
    dist = np.linalg.norm(vec, axis=-1).clip(1)
    degree = np.rad2deg(np.arccos(((vec * view[:, :, None]).sum(3) / dist).clip(-1, 1)))
    facing = np.exp(-degree / 6)
    focus = facing[ids, u]
    danger = facing[ids, :, u]
    close = np.exp(-dist[ids, u] / 700)
    counts = enemy.sum(1)
    order = np.argsort(~enemy, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    before = order[ids[:, None], (rank - 1) % counts[:, None].clip(1)]
    other = np.where(enemy, before, np.arange(10)[None, :])

    def wrong(z):
        alt = z[ids[:, None], other]
        np.testing.assert_array_equal(alt.sum(1), z.sum(1))
        return alt

    delta = p.forward(clock, (100 * r[:, None] + 10 * np.arange(10)[None, :] + u[:, None]) * 10**7 + t[:, None], "pair")
    hit = b["y"][:, 1] > 0.5
    truth = (delta == delta.min(1, keepdims=True)) & hit[:, None]
    np.testing.assert_array_equal(delta.min(1), b["events"][:, 1])
    assert not np.any(truth & ~enemy)
    truth = truth / truth.sum(1, keepdims=True).clip(1)
    np.testing.assert_allclose(truth.sum(1), hit)
    base = np.stack([danger, focus, close, danger * close, danger * focus, x[:, :, 5] / 100, x[:, :, 7] / 4500], axis=2)
    activity = np.concatenate((base, hist, hist * danger[:, :, None], hist * focus[:, :, None]), axis=2)

    def lanes(z):
        c = z.any(2)
        return np.stack((c, z.mean(2), danger * c, close * c, focus * c, danger * close * c), axis=2)

    groups = dict(
        activity=(),
        static=(can, wall),
        projected=(can, wall, short, long),
        reverse=(can, wall, back, far),
        actor=(can, wall, actor1, actor2),
        rival=(can, wall, rival1, rival2),
        rotate=(can, wall, wrong(short), wrong(long)),
        lag=(can, wall, prior),
    )
    named = {}
    aggregate = {}
    for name, masks in groups.items():
        blocks = [lanes(z) for z in masks]
        named[name] = np.concatenate([activity, *blocks], axis=2)
        aggregate[name] = np.column_stack([pooled, *[z.max(1) for z in blocks]])
    opened = can.any(2)
    future = short.any(2) | long.any(2)
    opening = future & ~opened
    descriptor = np.stack(
        (
            danger,
            focus,
            close,
            hist[:, :, 0],
            x[:, :, 5] / 100,
            x[:, :, 7] / 4500,
            opened,
            opening,
            wall.any(2) & ~opened,
        ),
        2,
    )
    b.update(
        hit=hit,
        truth=truth,
        enemy=enemy,
        opening=opening.any(1),
        clear=opened.any(1),
        new=opening,
        prior=opened,
        future=future,
        features=descriptor,
    )
    print(
        "clocks",
        len(r),
        "hits",
        hit.sum(),
        "ties",
        np.sum((truth > 0).sum(1) > 1),
        "multi",
        b["multi"].sum(),
        "opening",
        b["opening"].sum(),
        "source newly open",
        np.sum(truth * opening),
        flush=True,
    )
    return named, aggregate


def prices(b, core, tr, te):
    # Branch probabilities under the factual first source in training,
    # evaluated under every candidate and the no-hit branch at scoring.
    y = b["y"][:, 3:5]
    x, std = m.transform(core, tr)
    xx = std(core[te])
    flag = b["hit"][tr, None] * 4.0
    features = b["features"]
    observed = (features[tr] * b["truth"][tr, :, None]).sum(1)
    out = {}
    for key, context in (("source", np.c_[flag, observed * 2]), ("unnamed", flag)):
        coef = np.column_stack([m.logistic(np.c_[x, context], v, penalty=120) for v in y[tr].T])
        base = xx @ coef[: x.shape[1]]
        yes = base + 4 * coef[x.shape[1]]
        if key == "source":
            added = 2 * features[te] @ coef[x.shape[1] + 1 :]
            out[key] = np.concatenate((m.expit(base[:, None, :]), m.expit(yes[:, None, :] + added)), axis=1)
        else:
            out[key] = np.stack((m.expit(base), m.expit(yes)), axis=1)
    return out


def fit(b, named, aggregate, cv, wide):
    enemy = b["enemy"]
    hit = b["hit"]
    truth = b["truth"]
    bids = {}
    gates = {}
    branch = np.zeros((len(hit), 11, 2))
    anonymous = np.zeros((len(hit), 2, 2))
    raw = np.zeros((len(hit), 2))
    core = b["forms"]["resources"]

    def record(key, idx, v):
        bids.setdefault(key, np.zeros_like(truth))[idx] = v

    for tr, te in zip(*cv, strict=True):
        use = tr & hit
        test = te & enemy.any(1)
        table = prices(b, core, tr, te)
        branch[te] = table["source"]
        anonymous[te] = table["unnamed"]
        for name, w in named.items():
            if not wide and name in ("actor", "lag"):
                continue
            model = choice(w[use], truth[use], enemy[use], 10)
            record(name, test, model(w[test], enemy[test]))
            z = aggregate[name]
            x, std = m.transform(z, tr)
            gate = m.expit(std(z[test]) @ m.logistic(x, hit[tr], penalty=120))
            gates.setdefault(name, np.zeros(len(hit)))[test] = gate
            if name == "projected":
                weights = np.column_stack([m.logistic(x, y, penalty=120) for y in b["y"][tr, 3:5].T])
                raw[te] = m.expit(std(z[te]) @ weights)
                if wide:
                    for alt in ("rotate", "reverse"):
                        record("fixed_" + alt, test, model(named[alt][test], enemy[test]))
                    direct = choice(w[tr], truth[tr], enemy[tr], 60, z[tr])
                    v = direct(w[test], enemy[test], z[test])
                    mass = v.sum(1)
                    record("direct", test, v / mass[:, None])
                    gates.setdefault("direct", np.zeros(len(hit)))[test] = mass
    bids["uniform"] = enemy / enemy.sum(1, keepdims=True).clip(1)
    gate = gates["projected"]
    for name, v in bids.items():
        assert np.isfinite(v).all() and not np.any(v[~enemy])
        np.testing.assert_allclose(v.sum(1), enemy.any(1), atol=1e-7)
        gates.setdefault(name, gate)
        z = gates[name]
        assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1
        assert np.all(z[enemy.any(1)] > 0) and not z[~enemy.any(1)].any()

    def join(label, gate):
        return np.c_[1 - gate, label * gate[:, None]]

    shared = {name: join(v, gate) for name, v in bids.items()}
    joint = {name: join(v, gates[name]) for name, v in bids.items()}
    for v in joint.values():
        np.testing.assert_allclose(v.sum(1), 1)

    def value(z):
        return (z[:, :, None] * branch).sum(1)

    scored = {name: value(v) for name, v in joint.items()}
    scored.update(
        raw=raw,
        unnamed=(np.c_[1 - gate, gate][:, :, None] * anonymous).sum(1),
        oracle=value(join(truth, hit.astype(float))),
    )
    for name in ("static", "rotate", "uniform"):
        scored["shared_" + name] = value(shared[name])
    return bids, shared, joint, scored


def replay(b, name, idx, static, projected):
    q = idx[np.argmax((projected.max(1) - static.max(1))[idx])]
    f = b["frame"].iloc[q]
    u = projected[q].argmax()
    print(
        "replay",
        name,
        f.series,
        f.demo,
        f["round"],
        b["t"][q],
        g.slot(b["actor"][q]),
        "rival",
        g.slot(u),
        "p",
        round(float(static[q, u]), 5),
        round(float(projected[q, u]), 5),
        "new",
        bool(b["new"][q, u]),
        "actual",
        [g.slot(i) for i in np.flatnonzero(b["truth"][q])],
        "lags",
        b["events"][q],
        "win",
        bool(b["y"][q, 4]),
        flush=True,
    )


def alarms(rows, b, name, joint):
    q = joint[name][:, 1:]
    src = q.argmax(1)
    ids = np.arange(len(src))
    y = b["truth"][ids, src]
    pr = q.max(1)
    for scope, valid in (("round", np.ones(len(ids), bool)), ("fresh", b["opening"] & ~b["clear"])):
        for cut in (0.25, 0.5):
            idx = e.first_crossing(b, np.where(valid, pr, 0), cut)
            if not len(idx):
                continue
            positive = y[idx] > 0
            wrong = b["hit"][idx] & ~positive
            none = ~b["hit"][idx]
            assert np.all(positive.astype(int) + wrong + none == 1)
            rows.append(
                dict(
                    panel="alarm",
                    split="strict",
                    scope=scope,
                    design=name,
                    endpoint="source",
                    n=len(idx),
                    one=pr[idx].mean(),
                    two=y[idx].mean(),
                    threshold=cut,
                    hits=positive.sum(),
                    wrong=wrong.sum(),
                    no_hit=none.sum(),
                    rounds=len(np.unique(b["r"][valid])),
                    median_s=np.median(b["events"][idx[positive], 1]) / 64 if positive.any() else np.nan,
                )
            )
            if name == "projected" and cut == 0.25:
                for key, take in (("correct", positive), ("wrong", wrong), ("no_hit", none)):
                    seq = idx[take & b["new"][idx, src[idx]]]
                    if len(seq):
                        replay(b, scope + "_" + key, seq, joint["static"][:, 1:], q)
    group = np.digitize(pr, [0.1, 0.25, 0.5, 0.75])
    for i in range(5):
        idx = np.flatnonzero(group == i)
        if len(idx):
            g.summarize(
                rows,
                b["frame"].iloc[idx],
                "calibration",
                "strict",
                "bin_" + str(i),
                name,
                ["top"],
                pr[idx, None],
                y[idx, None],
            )


def report(rows, b, split, bids, shared, joint, scored):
    hit = b["hit"]
    truth = b["truth"]
    target = np.c_[~hit, truth]
    ids = np.arange(len(hit))
    conditional = {}
    risks = {}
    for name, v in bids.items():
        correct = truth[ids, v.argmax(1)]
        conditional[name] = np.c_[((v - truth) ** 2).sum(1), 1 - correct]
        z = joint[name]
        risks[name] = np.c_[
            ((shared[name] - target) ** 2).sum(1),
            ((z - target) ** 2).sum(1),
            (z[:, 0] - target[:, 0]) ** 2,
            ((z[:, 1:] - truth) ** 2).sum(1),
        ]
        if split != "strict":
            continue
        g.summarize(
            rows,
            b["frame"].iloc[hit],
            "calibration",
            split,
            "hit",
            name,
            ["conditional"],
            v[hit].max(1, keepdims=True),
            correct[hit, None],
        )
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            ["top", "any", "death", "win"],
            np.c_[z[:, 1:].max(1), 1 - z[:, 0], scored[name]],
            np.c_[correct, hit, b["y"][:, 3:5]],
        )
        if name in ("activity", "static", "projected", "rival", "direct"):
            alarms(rows, b, name, joint)
    downstream = {name: (v - b["y"][:, 3:5]) ** 2 for name, v in scored.items()}
    scopes = dict(
        all=ids, first=e.first(b, ids), multi=np.flatnonzero(b["multi"]), opening=np.flatnonzero(b["opening"])
    )
    if split == "strict":
        scopes.update(
            clear=np.flatnonzero(b["clear"]),
            blocked=np.flatnonzero(~b["clear"]),
            fresh=np.flatnonzero(b["opening"] & ~b["clear"]),
            different=np.flatnonzero(b["different"]),
        )
    for scope, idx in scopes.items():
        cases = idx[hit[idx]]
        main = scope in ("all", "first")
        arms = [(name, "projected") for name in ("activity", "static", "reverse", "rotate", "rival", "actor", "direct")]
        if main:
            arms += [(name, "projected") for name in ("uniform", "lag", "fixed_rotate", "fixed_reverse")]
            arms += [("static", "rival"), ("activity", "static")]
        p.score(rows, b, split, scope, cases, arms, conditional, ["brier", "error"], "conditional")
        p.score(rows, b, split, scope, idx, arms, risks, ["shared", "joint", "any_hit", "source"], "all_clocks")
        compare = [
            (name, "projected") for name in ("static", "raw", "unnamed", "rival", "shared_static", "shared_rotate")
        ]
        if main:
            compare += [
                (name, "projected") for name in ("activity", "reverse", "rotate", "direct", "shared_uniform", "oracle")
            ]
        p.score(rows, b, split, scope, idx, compare, downstream, ["death", "win"], "consequence")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    split=split,
                    scope=scope,
                    design="observed",
                    endpoint="first_damage",
                    n=len(idx),
                    hits=len(cases),
                    no_hit=len(idx) - len(cases),
                    source_opening=(truth[idx] * b["new"][idx]).sum(),
                    source_open=(truth[idx] * b["prior"][idx]).sum(),
                    death=b["y"][idx, 3].sum(),
                    wins=b["y"][idx, 4].sum(),
                )
            )


def main():
    d = development()[0]
    b = p.sample(d)
    named, aggregate = dataset(b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        bank = fit(b, named, aggregate, cv, split == "strict")
        report(rows, b, split, *bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "bustamitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
