"""Does the first five seconds change the payoff of a projected duel?

Fit two sequential landmark models using only each outer training fold.
The first predicts a completed plant, a no-plant round ending or continued
preplant play at +5s. The second predicts transitions through +15s for
continued play. A plant takes precedence over every later round ending.
A final payoff model distinguishes earlier plants, later plants and
continued preplant play. Every conditional probability starts at the
original pause. Average over all 29 Shoal states before scoring.

Keep the minimum casualty count implied by the first opposing gun kill,
reply and shooter death. The shooter could die to the second opposing
kill beyond the trade window. Do not count that death twice. For a
surviving opening shooter, an opposing elimination win without a plant
in the first five seconds is excluded. CT can still win on time. For
a team known to be wiped, rule out further preplant play. Use casualty counts when a
predicted survivor contradicts a wipe of that side. At a double wipe
allow the learned no-plant winner. Neither ambiguity was observed in
the labels but the forecast can assign a little probability to both.

Controls drop constraints at application, fit an unconstrained price,
exchange time labels, or change the forecast of a kill without changing its pair conditional
on timing. 'safety' multiplies the Shoalwatch step2 joint
forecast by the square root of the ratio of constrained to unconstrained
forecasts under the exact same fits. 'refit' changes that denominator
to a separate early closure and winner fit trained without the masks.
'wipe' drops only shooter survival restrictions. 'strong' uses the full
ratio. After the initial comparison, 'curve' and 'wide' add half of
the plant logit change over North. 'start' instead replaces Quay's
5s outcome weights and holds its 15s payoffs within each outcome.
The learned price is a statistical conditional expectation.
These development folds overlap. Series intervals hold forecasts fixed.
Run --split for each panel, then --score. With no arguments run all.
"""

import argparse
import time

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from keelearly16 import CASES, normalize, odds, solve
from larchearly16 import LINK, WIN, joint
from northearly16 import CASE, DEAD, FLIP, OPEN, TEAM, branches, data, integrate, shift
from northearly16 import path as previous
from order16 import weights
from passagegrid16 import read
from scipy.special import expit
from tidetail16 import intervals


def path(s):
    return OUT / f"tarnearly-{s}-local.npz"


# Ten disjoint outcomes: 6 continuations, 2 early plant values,
# 2 early no-plant winners. Collapse to the scoring horizons.
TO15 = np.eye(6)[[0, 1, 2, 3, 4, 5, 2, 3, 4, 5]]
TO5 = np.eye(4)[[0, 0, 0, 0, 0, 0, 1, 1, 2, 3]]


def setup():
    z = data()
    t = read()
    r = z["r"]
    n = len(r)
    code = z["code"]
    labels = t["y5"] - (t["y5"] >= 2)
    old = CASES[CASE]
    loss = old.copy()
    loss[OPEN, TEAM[OPEN]] = np.maximum(DEAD[OPEN], loss[OPEN, TEAM[OPEN]])
    remaining = z["count"][:, None] - loss[None]
    row = np.arange(n)
    assert remaining[row, code].min() >= 0
    wipe = remaining <= 0
    out = wipe.any(2)
    conflict = (OPEN & (DEAD == 0))[None] & wipe[:, np.arange(29), TEAM]
    assert not conflict[row, code].any()
    survived = (OPEN & (DEAD == 0))[None] & ~conflict
    block = z["clock"] <= 5
    # Force CT or T only when the no-plant round has already ended.
    # A surviving T can still lose if time runs out.
    force_ct = wipe[:, :, 0] | (survived & (TEAM == 1))
    force_t = wipe[:, :, 1] | ((survived & (TEAM == 0)) & ~block[:, None])
    both = force_ct & force_t
    assert not both[row, code].any()
    assert np.array_equal(both, wipe.all(2))
    force_t &= ~both
    force_ct &= ~both
    forced = force_ct | force_t
    must = out | block[:, None]
    assert not np.any(must[row, code] & (labels == 0))
    assert not np.any(force_ct[row, code] & (labels == 3))
    assert not np.any(force_t[row, code] & (labels == 2))
    assert not np.any((labels > 0) & (labels != z["target"].argmax(1)))
    with np.load(OUT / "quaygrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        pose = f["x"][:, :5].sum(1)
        np.testing.assert_array_equal(pose[:, 3] > 0, f["active"])
    with np.load(OUT / "pressgrid-local.npz") as f:
        carrier = f["carrier"][r]
        dist = f["dist"][r, :, -1, :, 0]
        live = f["live"][r]
    current = (carrier[:, None] * dist).sum(2).min(1)
    current = np.where(carrier.any(1), current, 1e5)
    reach = np.exp(-current[:, None] / np.array([200, 450, 900]))
    clock = z["clock"]
    race = (clock - 3.2 - current / 220) / 4
    ready = np.c_[
        pose[:, :12],
        pose[:, 18:],
        reach,
        expit(race),
        carrier.any(1),
        current <= 400,
        current <= 850,
        (live[:, None] & (dist < 500)).sum((1, 2)),
    ]
    z["plant_x"] = np.c_[z["plant_x"], ready].astype("f")
    z["end_x"] = np.c_[z["end_x"], pose[:, [0, 3, 9]], reach].astype("f")
    # Avoid constructing a dense pause x 29 x features array during
    # model fits. Only the grid of differing loss counts is expanded.
    lost, case = np.unique(loss, return_inverse=True, axis=0)
    post = (z["count"][:, None] - lost[None]).clip(min=0)
    count = z["count"][:, None]
    gap = post - count
    cost = gap / count
    state = np.concatenate(
        [
            2 * gap,
            2 * (post < 1),
            post == 1,
            cost,
            np.log((post + 0.25) / (count + 0.25)),
            gap * np.exp(-clock[:, None, None] / 20),
        ],
        2,
    ).astype("f")
    alive = OPEN & (DEAD == 0)
    mark = np.c_[branches(), np.eye(6)[CASE], (TEAM == 0) * alive, (TEAM == 1) * alive]
    y15 = z["target"].argmax(1)
    win = z["y"].astype(int)
    label = np.where(labels == 0, np.where(y15 < 2, 2 * y15 + win, 2 + y15), np.where(labels == 1, 6 + win, 6 + labels))
    target = np.eye(10)[label]
    np.testing.assert_array_equal(target @ TO15 @ LINK, z["target"])
    np.testing.assert_array_equal(target @ TO15 @ WIN, win)
    np.testing.assert_array_equal(target @ TO5, np.eye(4)[labels])
    z.update(
        mark=mark,
        state=state,
        offset=case,
        first=labels,
        must=must,
        forced=forced,
        attack=force_t,
        wiped=out & ~both,
        both=both,
        conflict=conflict,
        busy=pose[:, 0] > 0,
        small=z["count"].min(1) <= 2,
        truth=target,
    )
    return z


def model(z, a, b):
    n = len(z["r"])
    row = np.arange(n)
    spent = z["expire"]
    early = z["first"]
    plant = z["plant"]
    end = z["end"]
    code = z["code"]
    mark = z["mark"]
    features = z["state"]
    offset = z["offset"]
    full = features[row, offset[code]]
    x = {k: normalize(z[k], a) for k in ("plant_x", "end_x")}
    x["value"] = z["value"]

    def estimate(k, y, mask, ridge, train_extra=None, query=None):
        u = np.flatnonzero(a & mask)
        raw = x[k]
        aug = np.c_[raw[u], full[u], mark[code[u]]]
        if train_extra is not None:
            aug = np.c_[aug, train_extra[u]]
        co = solve(aug, y[u], np.ones(len(u)), ridge)
        j = raw.shape[1]
        m = j + full.shape[1]
        l = m + mark.shape[1]
        common = (raw[b] @ co[:j] + co[-1])[:, None]
        eta = common + (features[b] @ co[j:m])[:, offset] + mark @ co[m:l]
        if query is None:
            return expit(eta)
        return [expit(eta + q @ co[l:-1]) for q in query]

    take1 = estimate("plant_x", early == 1, row >= 0, 120)
    take2 = estimate("plant_x", plant, early == 0, 120)
    must = z["must"][row, code]
    close1 = estimate("end_x", early >= 2, (early != 1) & ~must, 95)
    close2 = estimate("end_x", end, (early == 0) & ~plant & ~spent, 95)
    close2[spent[b]] = 1
    train = end & ~((early >= 2) & z["forced"][row, code])
    side1, side2 = estimate("end_x", z["y"], train, 75, 3.0 * (early >= 2)[:, None], np.array([[3.0], [0.0]]))
    cont, late, fast = estimate(
        "value", z["y"], ~end, 30, 3.0 * np.c_[plant, early == 1], np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0]])
    )

    free = estimate("end_x", early >= 2, (early != 1) & (z["clock"] > 5), 95)
    free_side, _ = estimate("end_x", z["y"], end, 75, 3.0 * (early >= 2)[:, None], np.array([[3.0], [0.0]]))

    def combine(guard):
        finish = np.where(z["must"][b] if guard else (z["clock"][b, None] <= 5), 1.0, close1)
        winner = np.where(z["forced"][b], z["attack"][b], side1) if guard else side1
        if guard == "refit":
            finish = np.where(z["clock"][b, None] <= 5, 1.0, free)
            winner = free_side
        if guard == "wipe":
            winner = np.where(z["wiped"][b], z["attack"][b], side1)
        play = (1 - take1) * (1 - finish)
        done = (1 - take1) * finish
        wait = play * (1 - take2) * (1 - close2)
        planted = play * take2
        over = play * (1 - take2) * close2
        q = np.stack(
            [
                wait * (1 - cont),
                wait * cont,
                planted * (1 - late),
                planted * late,
                over * (1 - side2),
                over * side2,
                take1 * (1 - fast),
                take1 * fast,
                done * (1 - winner),
                done * winner,
            ],
            2,
        )
        np.testing.assert_allclose(q.sum(2), 1, atol=1e-7)
        assert q.min() >= 0
        return q

    return combine(True), combine(False), combine("refit"), combine("wipe")


def fit(z, split):
    start = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        tr, te = f[split + "_train"], f[split + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    out = np.full((use.sum(), 29, 10), np.nan, dtype="f")
    bare = np.full_like(out, np.nan)
    free = np.full_like(out, np.nan)
    wipe = np.full_like(out, np.nan)
    for i, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(z["series"][a]) & set(z["series"][b])
        out[b[use]], bare[b[use]], free[b[use]], wipe[b[use]] = model(z, a, b)
        if i % 12 == 0:
            print(split, i, round(time.perf_counter() - start, 1), flush=True)
    assert np.isfinite(out).all() and np.isfinite(bare).all()
    np.savez(path(split), r=z["r"][use], branch=out, loose=bare, refit=free, wipe=wipe)
    print(split, round(time.perf_counter() - start, 1), flush=True)


def normalize_p(q):
    np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
    assert q.min() >= -1e-8
    q = q.clip(min=0)
    return q / q.sum(1, keepdims=True)


def priced(z, s):
    with np.load(path(s)) as f:
        r = f["r"]
        branch = f["branch"]
        loose = f["loose"]
        free = f["refit"]
        wiped = f["wipe"]
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    with np.load(OUT / f"shoalscore-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        q = normalize_p(f["mix_time_team"])
        old = normalize_p(f["mix_pine"])
        blank = normalize_p(f["mix_time_blank"])
        team = normalize_p(f["mix_team"])
    with np.load(previous(s)) as f:
        np.testing.assert_array_equal(r, f["r"])
        before = f["branch"]
    # Quay predicts a concurrent site state. Collapse all four cases
    # in which the round is still preplant at +5. Pool the equal-clock
    # and round-trained networks before normalizing conditional payoffs.
    quay = []
    for k in ["joint", "round"]:
        with np.load(OUT / f"quaynet-{s}-{k}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            v = f["chain"].astype(float)
        fine = np.column_stack([v[:, :4].sum(1), v[:, 4, 2:4], v[:, 5, 4], v[:, 6, 5]])
        np.testing.assert_allclose(fine @ TO15, v.sum(1), atol=2e-7)
        quay.append(normalize_p(fine))
    joint5 = np.mean(quay, 0)
    fine = dict(
        guard=integrate(q, branch),
        loose=integrate(q, loose),
        pine=integrate(old, branch),
        blank=integrate(blank, branch),
        rotate=integrate(q[:, FLIP], branch),
        team=integrate(team, branch),
        quay=joint5,
    )
    fine.update(
        refit=integrate(q, free),
        wipe=integrate(q, wiped),
        prior_loose=integrate(old, loose),
        reverse_loose=integrate(q[:, FLIP], loose),
        blank_loose=integrate(blank, loose),
    )

    # Reallocate only 5s masses while retaining each model's forecast
    # of +15s conditional on the +5s event. Neither uses an actual event.
    def replace(a, b):
        ratio = np.divide(b @ TO5, a @ TO5, out=np.zeros((len(a), 4)), where=a @ TO5 > 0)
        return normalize_p(a * (ratio @ TO5.T))

    guard = fine["guard"]
    fine["rest"] = replace(guard, joint5)
    fine["five"] = replace(joint5, guard)
    fine["loose_five"] = replace(joint5, fine["loose"])
    fine["pine_five"] = replace(joint5, fine["pine"])
    fine["blank_five"] = replace(joint5, fine["blank"])
    fine["rotation_five"] = replace(joint5, fine["rotate"])
    for k, p in fine.items():
        fine[k] = normalize_p(p)
    val = {k: v @ TO15 for k, v in fine.items()}
    val["north"] = integrate(q, before)
    val["old_north"] = integrate(old, before)
    return r, ix, val, fine, q


def transfer(s, r, policy, p):
    with np.load(OUT / f"shoalwatch-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        ref = f["step2"]

    def project(q, w):
        flow = q @ LINK
        return joint(flow, q[:, [1, 3]] / flow[:, :2].clip(min=1e-10), w)

    # Preserve the actual first-stage flow or winner in selected tests.
    pred = dict(step2=ref)
    tests = dict(
        replace=("guard", "north"),
        looser=("loose", "north"),
        safety=("guard", "loose"),
        timing=("guard", "pine"),
        alt=("guard", "blank"),
        switch=("guard", "rotate"),
        full=("guard", "quay"),
        start=("five", "quay"),
        stale=("pine_five", "quay"),
        flip=("rotation_five", "quay"),
        open=("loose_five", "quay"),
        base=("blank_five", "quay"),
        phase=("guard", "rest"),
        tail=("rest", "quay"),
        refit=("guard", "refit"),
        wipe=("wipe", "loose"),
        actor=("guard", "wipe"),
        prior_guard=("pine", "prior_loose"),
        reverse_guard=("rotate", "reverse_loose"),
        blank_guard=("blank", "blank_loose"),
        match=("team", "guard"),
    )
    for label, (key, control) in tests.items():
        after, before = p[key], p[control]
        pred[label] = shift(ref, after, before, 0.5)
        if label in ("replace", "full", "start", "phase", "tail", "safety", "timing", "stale", "flip", "open", "base"):
            flow = shift(ref, after @ LINK, before @ LINK, 0.5)
            pred[label + "_fixed"] = project(flow, ref @ WIN)
            gain = odds(after @ WIN) - odds(before @ WIN)
            pred[label + "_winner"] = project(ref, expit(odds(ref @ WIN) + 0.5 * gain))
    # The previous adjustment used the North branch likelihood ratio.
    # Exchange it for the guarded chain's increment from the same
    # underlying probability change, keeping the learned Shoal win.
    redo = shift(ref, p["old_north"], p["north"], 0.5)
    pred["redo"] = shift(redo, p["guard"], p["pine"], 0.5)
    pred["redo_fixed"] = project(pred["redo"], ref @ WIN)
    pred["strong"] = shift(ref, p["guard"], p["loose"])
    pred["light"] = shift(ref, p["guard"], p["loose"], 0.25)
    pred["both"] = shift(pred["safety"], p["guard"], p["north"], 0.5)
    # Exploratory. Keep the survival adjustment, then transfer only
    # the plant logit change over North. Conditionals given plant
    # status remain intact. Also try the five-second winner update.
    delta = odds(p["guard"] @ LINK[:, 1]) - odds(p["north"] @ LINK[:, 1])
    for k, key in (("curve", "safety"), ("wide", "strong")):
        v = pred[key] * np.exp(0.5 * delta.clip(-2, 2)[:, None] * LINK[:, 1])
        pred[k] = v / v.sum(1, keepdims=True)
        pred[k + "_start"] = project(pred[k], pred["start"] @ WIN)
    for k, v in pred.items():
        assert v.min() >= -1e-7, k
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
    return pred


def loss(p, y):
    e = p - y
    return dict(
        resolution=np.square(e @ LINK).sum(1),
        win=(e @ WIN) ** 2,
        plant=(e @ LINK[:, 1]) ** 2,
        ending=(e[:, 4] + e[:, 5]) ** 2,
        joint=np.square(e).sum(1),
    )


def compare(rows, s, policy, scope, frame, bank, tests, sel):
    sub = frame.iloc[sel]
    w = weights(sub) if policy == "review" else np.ones(len(sub)) / len(sub)
    for key in next(iter(bank.values())):
        a = np.column_stack([bank[x][key][sel] for x, y in tests])
        b = np.column_stack([bank[y][key][sel] for x, y in tests])
        ci = intervals(sub, w, a - b)
        ci.update(base=w @ a, score=w @ b, gain=w @ (a - b))
        for j, (ref, k) in enumerate(tests):
            rows.append(
                dict(
                    split=s,
                    policy=policy,
                    scope=scope,
                    task=key,
                    ref=ref,
                    model=k,
                    n=len(sub),
                    **{name: v[j] for name, v in ci.items()},
                )
            )


def report():
    z = setup()
    d = development()[0]
    rows = []
    for s in SPLITS:
        r, ix, p, fine, q = priced(z, s)
        frame = d.iloc[r].reset_index(drop=True)
        y = z["truth"][ix]
        labels = y @ TO15
        all_ = r >= 0
        for policy in ("clock", "review"):

            def early(v, y=y):
                e = v - y
                return dict(
                    flow5=np.square(e @ TO5).sum(1),
                    plant5=(e @ TO5[:, 1]) ** 2,
                    end5=(e[:, 8] + e[:, 9]) ** 2,
                    joint10=np.square(e).sum(1),
                )

            tests = [(k, "guard") for k in ("quay", "loose", "pine", "rotate", "team", "blank", "refit", "wipe")]
            compare(rows, s, policy, "early", frame, {k: early(v) for k, v in fine.items()}, tests, all_)
            tests = tests + [("north", "guard"), ("quay", "five"), ("quay", "rest")]
            compare(rows, s, policy, "price", frame, {k: loss(v, labels) for k, v in p.items()}, tests, all_)
            forecasts = transfer(s, r, policy, p)
            values = {k: loss(v, labels) for k, v in forecasts.items()}
            tests = [("step2", k) for k in forecasts if k != "step2"]
            tests += [
                ("looser", "replace"),
                ("stale", "start"),
                ("flip", "start"),
                ("open", "start"),
                ("base", "start"),
            ]
            tests.extend(
                [(k, "safety") for k in ("prior_guard", "reverse_guard", "blank_guard", "wipe", "refit", "light")]
            )
            tests.extend([("safety", k) for k in ("strong", "curve", "wide", "both")])
            compare(rows, s, policy, "all", frame, values, tests, all_)
            keys = [
                "replace",
                "safety",
                "start",
                "start_fixed",
                "phase",
                "full",
                "tail",
                "redo",
                "strong",
                "curve",
                "wide",
                "curve_start",
                "wide_start",
                "both",
                "refit",
                "actor",
                "wipe",
            ]
            for scope, mask in {
                "small": z["small"][ix],
                "large": ~z["small"][ix],
                "idle": ~z["busy"][ix],
                "danger": q[:, 0] < 0.5,
            }.items():
                compare(rows, s, policy, scope, frame, values, [("step2", k) for k in keys], mask)
            np.savez(OUT / f"tarnearly-{s}-{policy}-local.npz", r=r, **{k: forecasts[k] for k in keys})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tarnearly.csv", index=False, float_format="%.10f")
    print(
        out.query(
            "split=='strict' and policy=='review' and scope=='all' and ref=='step2' "
            "and model in ['replace','start','phase','full','safety'] and task in ['resolution','win']"
        ).to_string(index=False)
    )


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
