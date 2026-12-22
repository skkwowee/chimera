"""Garnet. Price a wounded teammate and the chance of cover.

At +16 ticks in Feldsparcue's unchanged-roster sample use only public
information and friendly telemetry. Assume sharing of pose, equipment,
health and firearm histories. Neither attacker identity, loadout, world
pose nor actual damage dealt enters inference. Shooter identity is
needed in sampling and label construction only. No claims about actual
perception or intention. Prior rounds are public history from this demo
within the current side block. Generate the anonymous public weapon log
with dolomitevalue16.py --feed > /tmp/ch16-dolomite-feed.log.

Primary. Compare Rescue with Direct on held strict friendly win Brier.
Both infer opponent mean freeze buy as in Dolomite. Direct predicts win
using the same dynamic evidence and conditional purchase distribution.
Rescue predicts victim loss within two seconds of the pause, then enemy
shooter loss given each possible victim outcome, then whether a teammate
(other than victim) scores a firearm kill against the shooter when lost.
These six endings include both kill orders. Rescue prices train with
observed states and prices for the public and friendly ledger. At test
integrate six hypothetical endings within each of three hypothetical
enemy buy tiers and marginalize. No future outcomes or held estimates
are used in training. Estimate probabilities that a teammate gets a
trade after the original attacker kills the victim within the same
window by a final conditional model. Early round endings stay in scope.

Ledger omits unknown buy and dynamic wound information. Inferred adds
buy uncertainty. Duel drops attribution in pricing. Same uses the full
Direct inputs in conditional win pricing. Prior substitutes impact-time
positions and older firearm activity, Wrong rotates helper activity among
living teammates. For both controls keep the current resource ledger
and buy distribution. Compare opportunity to basic predictions from
the ledger and conditional buy alone. First is per side per round.
Still estimates the intermediate from Ledger and conditional buys.
Victim updates only victim mortality, Attacker only shooter mortality
and conversion conditional on victim outcome. Old_mates and Old_victim
substitute impact observations at inference. Refit estimates a fresh
model of these endpoints with stale inputs. Rest_base conditions the
nonparticipant margin on the pair branch and ledger but omits dynamics,
Separate omits pair branch dependence in that margin forecast, and
Extra_wrong cycles teammates' dynamic histories (as for Wrong) only
when forecasting this margin. For the .20 trade alert keep the first
crossing per side per round, using highest probability to resolve ties.
Report observed rate, forecast and Brier on selected alerts. Examples
show high-scoring transfers and misses, not prescriptive guidance.
In a high-scoring trade miss a second enemy killed the victim. Burst
adds only timestamped friendly HP loss (coalesce same-tick damage),
through the forecast, to the conditional trade probability within
victim-dead and teammate-killed-attacker. No source, weapon or
credit information. Multi is a retrospective diagnostic on held
probabilities, restricted to injuries with HP from another opposing
gun during the first sixteen ticks. No such filter for forecasts.
Strict keeps out test clubs, event and map. Teams keeps out clubs
and event, Maps keeps out map. Refits and injuries overlap. Intervals resample series at fixed scores.

Exploratory after primary. Beyond conditions win on how the rest of
the roster fares, integrating 18 states (six pair endings by net
casualty sign among other players). Estimate chance of more enemy
casualties, then more friendly ones otherwise. Enforce zero chance
of extra enemy losses with a solo attacker. Other tests separate
the victim survival signal from changes in expected enemy mortality,
and shift helper versus victim update timing independently. Carry
all earlier round endings, no filtering for exchanged fire. For
stronger direct comparators shrink the movement and pose block to
one third magnitude with Ledger terms unchanged (Shrink) or use
just current victim and friendly fire summaries (Compact). Public
current roster checked against death announcements. The trade here
requires any teammate's later gun kill against the original shooter
after that shooter's gun kill on the victim, allowing a different
helper than the first responder in Feldsparcue.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import evaluate, first, ledger, logistic, scale
from dolomitevalue16 import align, announced, past, target
from feldsparcue16 import OUT, build, dataset
from grovegrid16 import routes
from scipy.special import expit


def features(t, d):
    r = t["r"]
    s = t["side"]
    a = t["injured"][:, -1]
    b = t["track"][:, -1]
    g = t["g"]
    n = t["size"] + 1
    m = t["other"]
    start = t["begin"]
    assert t["age"] == 16

    def sumall(x, y):
        return x + np.add.reduceat(y, start, axis=0)

    def peak(x):
        return np.maximum.reduceat(x, start, axis=0)

    def mat(p):
        hp, armor, gear = p[:, 5:8].T
        return np.c_[hp / 100, armor / 100, gear / 4000, (hp > 50) & (armor > 0) & (gear >= 3200), hp <= 50, armor > 0]

    own = sumall(mat(a), mat(b))
    team = own / n[:, None]
    stops = t["tick"] + t["age"]
    h = dict(r=r, tick=stops, side=s, size=n)
    ev, level = align()
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    for q, (l, u) in enumerate(zip(lo, hi, strict=True)):
        b0 = ev[l:u, 3]
        dead = (ev[l:u, 1] <= stops[q]) & (b0 >= 0)
        assert n[q] == 5 - ((b0[dead] // 5) == s[q]).sum()
        assert m[q] == 5 - ((b0[dead] // 5) != s[q]).sum()
    public = np.c_[past(d, h, ev, level), announced(h, ev, level)[:, 0]]
    book = ledger(d, h)
    now = t["clock"] + t["age"] / 64
    post = a[:, 13] > 0
    deadline = np.exp(-np.maximum(0, 115 - now) / 15)
    pistol = np.isin(t["frame"]["round"], [1, 13])
    assert (a[:, 5] > 0).all()
    p = np.concatenate((a, b))
    row = np.r_[np.arange(len(a)), g]
    distance = routes(d, r[row], p[:, None, None])[:, 0, 0]
    access = np.exp(-distance / 850)
    allsite = sumall(access[: len(a)], access[len(a) :])
    best = allsite.max(1)
    weak = allsite.min(1)
    stock = np.c_[
        n,
        m,
        n * n,
        m * m,
        (n - m) / (n + m),
        m == 1,
        n == 2,
        s,
        s * (n - m),
        post,
        post * s,
        now,
        (1 - 2 * s) * deadline,
        pistol,
        own,
        team,
        book,
        best,
        weak,
        best * s,
        weak * s,
        best * deadline * (1 - 2 * s),
    ]

    def motion(when, rotate):
        v = t["injured"][:, when]
        x = t["track"][:, when]
        previous = t["track"][:, when - 1]
        vs = t["injured"][:, when - 1]
        history = t["vnow"] if when == -1 else t["victim"]
        reports = t["now"] if when == -1 else t["old"]
        if rotate:
            reports = reports[t["wrong"]]

        def heading(p):
            yaw = np.deg2rad(p[:, 3])
            return np.c_[np.cos(yaw), np.sin(yaw)]

        delta = v[g, :2] - x[:, :2]
        gap = np.linalg.norm(delta, axis=1)
        link = delta / np.maximum(gap[:, None], 1)
        near = np.exp(-gap / 550)
        looking = (link * heading(x)).sum(1)
        face = (heading(x) * heading(v)[g]).sum(1)
        closing = (link * (x[:, :2] - previous[:, :2])).sum(1) / 64
        fire = reports[:, 6]
        loaded = (x[:, 8] > 0) & (x[:, 9] == 0)
        armed = loaded * (x[:, 7] >= 3200)
        move = np.c_[
            near,
            near * looking,
            near * face,
            near * closing,
            fire,
            near * fire,
            near * fire * face,
            near * armed,
            near * loaded * face,
            near * (x[:, 14] > 0),
            reports[:, :6],
            near * reports[:, 4],
        ]
        turn = (heading(v) * heading(vs)).sum(1)
        drift = np.linalg.norm(v[:, :2] - vs[:, :2], axis=1)
        return np.c_[
            mat(v),
            v[:, 8] > 0,
            v[:, 9:12],
            v[:, 14] > 0,
            v[:, 5] - vs[:, 5],
            history,
            turn,
            drift,
            peak(move),
            np.add.reduceat(move, start, axis=0) / (n[:, None] - 1),
        ]

    return (
        np.array(stock, "f"),
        np.array(public, "f"),
        [motion(-1, False), motion(-2, False), motion(-1, True)],
        target(h),
    )


def events(t, raw):
    row = t["r"]
    tick = t["tick"] + t["age"]
    death = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    start, end = np.searchsorted(death[:, 0], [row, row + 1])
    count = end - start
    u = np.repeat(np.arange(len(row)), count)
    q = np.arange(len(u)) + (start - count.cumsum() + count)[u]
    _, time, i, j, gun, _, _ = death[q].T
    dt = time - tick[u]
    mask = (dt > 0) & (dt <= 128)
    v = t["v"][u]
    k = t["k"][u]

    def when(m):
        ans = np.full(len(row), 999)
        which = m & mask
        np.minimum.at(ans, u[which], dt[which])
        return ans

    hurt = when(j == v)
    down = when(j == k)
    finished = when((j == v) & (i == k) & (gun == 1))
    assisted = when((j == k) & (i >= 0) & (i // 5 == v // 5) & (i != v) & (gun == 1))
    trade = (finished < assisted) & (assisted <= 128)
    extra = mask & (j >= 0) & (j != v) & (j != k)
    net = np.bincount(u[extra], np.where(j[extra] // 5 == v[extra] // 5, -1, 1), minlength=len(row))
    assert not ((net > 0) & (t["other"] <= 1)).any()
    return np.c_[hurt <= 128, down <= 128, assisted <= 128, trade, np.sign(net) + 1].astype("f"), np.c_[hurt, down]


def mixprob(x, xs, buy, b, fate):
    # Branch indicators are training labels. Enumerate them at prediction.
    a, d, h, t = fate[:, :4].T
    n = x.shape[1]

    def factor(y, cond, filter):
        design = np.c_[x, buy * 4, cond * 3].astype("f")
        w = logistic(design[filter], y[filter])
        base = (xs @ w[:n])[:, None] + 4 * w[None, n : n + 3]
        return np.stack([expit(base), expit(base + 3 * w[-1])], 2)

    both = np.ones(len(a), bool)
    p1 = factor(a, np.zeros_like(a), both)[:, :, 0]
    u = np.stack((1 - p1, p1), 2)
    p2 = factor(d, a, both)
    p3 = factor(h, a, d > 0)
    mass = np.stack((1 - p2, p2 * (1 - p3), p2 * p3), 3) * u[:, :, :, None]
    q = mass.reshape(len(xs), 3, 6) * b[:, :, None]
    np.testing.assert_allclose(q.sum((1, 2)), 1, atol=1e-5)
    hit = (q[:, :, 3:]).sum((1, 2))
    fallen = q[:, :, [1, 2, 4, 5]].sum((1, 2))
    helped = q[:, :, [2, 5]].sum((1, 2))
    pt = factor(t, np.zeros_like(a), (h * a) > 0)[:, :, 0]
    trade = (q[:, :, 5] * pt).sum(1)
    return q, np.c_[hit, fallen, helped, trade]


def rest(x, xs, buy, labels, states, m, conditional=True):
    # Train on realized branches. At inference evaluate every branch.
    a = labels[:, 4]
    design = np.c_[x, 4 * buy, 3 * np.eye(6, dtype="f")[states] * int(conditional)]
    z = a < 2
    w = np.stack([logistic(design, (a == 2).astype("f")), logistic(design[z], (a[z] == 0).astype("f"))], 1)
    p = expit((xs @ w[:-9])[:, None, None] + 4 * w[None, -9:-6, None] + 3 * w[None, None, -6:])
    pos = p[:, :, :, 0] * (m > 1)[:, None, None]
    neg = (1 - pos) * p[:, :, :, 1]
    return np.stack([neg, 1 - pos - neg, pos], 3)


def price(x, xs, buy, win, cond, nstates=6):
    y = np.eye(nstates, dtype="f")[cond]
    design = np.c_[x, buy * 4, y * 4]
    w = logistic(design, win)
    n = x.shape[1]
    return expit((xs @ w[:n])[:, None, None] + 4 * w[None, n : n + 3, None] + 4 * w[None, None, n + 3 :])


def solve(t, split, stock, pub, moves, buy, labels):
    y = t["win"].astype("f")
    states = (labels[:, 0] * 3 + labels[:, 1] + labels[:, 2]).astype(int)
    duel = (labels[:, 0] * 2 + labels[:, 1]).astype(int)
    allx = np.c_[stock, pub]
    scores = {
        k: np.zeros(len(y))
        for k in ("ledger", "inferred", "direct", "rescue", "same", "duel", "still", "prior", "wrong")
    }
    for key in (
        "beyond",
        "shrink",
        "compact",
        "victim",
        "attacker",
        "old_mates",
        "old_victim",
        "rest_base",
        "separate",
        "extra_wrong",
        "refit",
    ):
        scores[key] = np.zeros(len(y))
    pred = {k: np.zeros_like(labels[:, :4]) for k in ("rescue", "still", "prior", "wrong")}
    losses = t["burst"] if "burst" in t else burst(t, np.load(OUT / "popfire-local.npz")["events"])[0]
    pred["burst"] = np.zeros_like(pred["rescue"])
    for tr0, te0 in t["folds"][split]:
        tr = tr0[t["group"]]
        te = te0[t["group"]]
        assert not np.intersect1d(t["r"][tr], t["r"][te]).size
        train = buy[tr]
        y0 = y[tr]
        x = scale(stock, tr)(stock)
        base = scale(allx, tr)(allx)
        w = np.stack([logistic(base[tr], 1 - train[:, 0]), logistic(base[tr], train[:, 2])], 1)
        high, low = np.sort(expit(base[te] @ w), axis=1).T
        b = np.c_[1 - low, low - high, high]
        scores["ledger"][te] = expit(x[te] @ logistic(x[tr], y0))

        def direct(inp, tr=tr, te=te, train=train, y0=y0, b=b):
            coef = logistic(np.c_[inp[tr], 4 * train], y0)
            return (b * expit((inp[te] @ coef[:-3])[:, None] + 4 * coef[-3:])).sum(1)

        scores["inferred"][te] = direct(x)
        norm = scale(moves[0], tr)
        full = np.c_[x, norm(moves[0])[:, 1:]]
        scores["direct"][te] = direct(full)
        scores["shrink"][te] = direct(np.c_[x, norm(moves[0])[:, 1:] / 3])
        scores["compact"][te] = direct(np.c_[x, norm(moves[0])[:, [1, 4, 7, 13, 14, 19, 22, 23, 27]]])
        allstate = states * 3 + labels[:, 4].astype(int)
        compact = price(x[tr], x[te], train, y0, allstate[tr], 18).reshape(te.sum(), 3, 6, 3)

        value = price(x[tr], x[te], train, y0, states[tr])
        richer = price(full[tr], full[te], train, y0, states[tr])
        pair = price(x[tr], x[te], train, y0, duel[tr], 4)[:, :, [0, 1, 1, 2, 3, 3]]
        old = np.c_[x, norm(moves[1])[:, 1:]]
        wrong = np.c_[x, norm(moves[2])[:, 1:]]
        remainder, extra_wrong = np.split(
            rest(
                full[tr],
                np.concatenate((full[te], wrong[te])),
                train,
                labels[tr],
                states[tr],
                np.tile(t["other"][te], 2),
            ),
            2,
        )
        separate = rest(full[tr], full[te], train, labels[tr], states[tr], t["other"][te], False)
        rest_base = rest(x[tr], x[te], train, labels[tr], states[tr], t["other"][te])
        cut = x.shape[1] + 21
        test = np.concatenate(
            [full[te], old[te], wrong[te], np.c_[full[te, :cut], old[te, cut:]], np.c_[old[te, :cut], full[te, cut:]]]
        )
        paths, ps = mixprob(full[tr], test, train, np.tile(b, (5, 1)), labels[tr])
        for key, qs, prob in zip(
            ("rescue", "prior", "wrong", "old_mates", "old_victim"), np.split(paths, 5), np.split(ps, 5), strict=True
        ):
            scores[key][te] = (qs * value).sum((1, 2))
            if key in pred:
                pred[key][te] = prob
            if key == "rescue":
                scores["duel"][te] = (qs * pair).sum((1, 2))
                scores["same"][te] = (qs * richer).sum((1, 2))
                for kpath, law in (
                    ("beyond", remainder),
                    ("rest_base", rest_base),
                    ("separate", separate),
                    ("extra_wrong", extra_wrong),
                ):
                    scores[kpath][te] = (qs[:, :, :, None] * law * compact).sum((1, 2, 3))
        refit, _ = mixprob(old[tr], old[te], train, b, labels[tr])
        scores["refit"][te] = (refit * value).sum((1, 2))
        qs = paths[: te.sum()]
        sx = np.c_[full, scale(losses, tr)(losses)[:, 1:]]
        use = tr & (states == 5)
        w = logistic(np.c_[sx[use], 4 * buy[use]], labels[use, 3])
        pt = expit((sx[te] @ w[:-3])[:, None] + 4 * w[-3:])
        pred["burst"][te, 3] = (pt * qs[:, :, 5]).sum(1)
        initial, pred["still"][te] = mixprob(x[tr], x[te], train, b, labels[tr])
        scores["still"][te] = (initial * value).sum((1, 2))
        for key, mass, restmass in (("victim", qs, initial), ("attacker", initial, qs)):
            marginal = mass.reshape(len(mass), 3, 2, 3).sum(3, keepdims=True)
            restmass = restmass.reshape(len(mass), 3, 2, 3)
            cond = restmass / restmass.sum(3, keepdims=True).clip(min=1e-15)
            scores[key][te] = ((marginal * cond).reshape(qs.shape) * value).sum((1, 2))
    scores["half"] = (scores["direct"] + scores["rescue"]) / 2
    pred["burst"][:, :3] = pred["rescue"][:, :3]
    return scores, pred


def burst(t, raw):
    rows = t["r"]
    lo, hi = np.searchsorted(raw[:, 0], [rows, rows + 1])
    arr = np.zeros((len(rows), 17))
    extra = np.zeros(len(rows), bool)
    for k, (u, v) in enumerate(zip(lo, hi, strict=True)):
        _, stamp, i, j, gun, kind, hp = raw[u:v].T
        dt = stamp - t["tick"][k]
        use = (dt >= 0) & (dt <= 16) & (j == t["v"][k]) & (kind == 0) & (hp > 0)
        np.add.at(arr[k], dt[use], hp[use])
        extra[k] = (use & (i >= 0) & (i != t["k"][k]) & (i // 5 != t["side"][k]) & (gun == 1)).any()
    gap = np.diff(np.where(arr > 0, np.arange(17), 100))
    rapid = ((gap > 0) & (gap < 4)).any(1)
    count = (arr > 0).sum(1)
    return np.c_[count, rapid, count >= 4, arr.sum(1), arr.max(1), (arr[:, -4:] > 0).any(1)], extra


def main():
    data = dataset()
    d, _, _, raw = data
    t = build(data, 16)
    stock, pub, moves, buy = features(t, d)
    labels, delay = events(t, raw)
    t["burst"], extra = burst(t, raw)
    print("outcomes", labels[:, :4].sum(0), np.bincount(labels[:, 4].astype(int)), flush=True)
    firsts = first(2 * t["r"] + t["side"], t["tick"], np.zeros(len(t["r"])), np.ones(len(t["r"]), bool))
    masks = dict(all=np.arange(len(t["r"])), first=firsts, later=np.setdiff1d(np.arange(len(t["r"])), firsts))
    rows = []
    for split in t["folds"]:
        score, pred = solve(t, split, stock, pub, moves, buy, labels)
        print(split, {k: round(float(((p - t["win"]) ** 2).mean()), 7) for k, p in score.items()}, flush=True)
        if split == "strict":
            for target_label in (1, 0):
                idx = np.flatnonzero((labels[:, 3] == target_label) & (t["size"] > 1))
                i = idx[np.argmax(pred["rescue"][idx, 3])]
                print(
                    "case",
                    t["frame"].iloc[i]["map"],
                    t["frame"].iloc[i]["round"],
                    t["r"][i],
                    t["tick"][i],
                    t["v"][i],
                    pred["rescue"][i],
                    delay[i],
                    t["win"][i],
                    pred["burst"][i, 3],
                    score["direct"][i],
                    score["rescue"][i],
                    score["beyond"][i],
                    flush=True,
                )
        for scope, keep in (("all", np.ones(len(extra), bool)), ("multi", extra), ("single", ~extra)):
            ix = np.flatnonzero(keep)
            evaluate(
                rows,
                split,
                "friendly",
                scope,
                t["frame"].iloc[ix].reset_index(drop=True),
                labels[ix, 3].astype(float),
                {k: v[ix, 3] for k, v in pred.items()},
                [("rescue", "burst")],
                np.ones(len(ix)),
                task="trade",
            )
        call = first(2 * t["r"] + t["side"], t["tick"], pred["rescue"][:, 3], pred["rescue"][:, 3] >= 0.20)
        print(
            "calls", split, len(call), labels[call, 3].sum(), np.median(delay[call[labels[call, 3] > 0], 1]), flush=True
        )
        evaluate(
            rows,
            split,
            "friendly",
            "alert20",
            t["frame"].iloc[call].reset_index(drop=True),
            labels[call, 3].astype(float),
            {k: v[call, 3] for k, v in pred.items()},
            [("still", "rescue")],
            np.ones(len(call)),
            task="trade",
        )
        for scope, ix in masks.items():

            def report(bank, task, a, tests, split=split, scope=scope, ix=ix):
                evaluate(
                    rows,
                    split,
                    "friendly",
                    scope,
                    t["frame"].iloc[ix].reset_index(drop=True),
                    a[ix].astype(float),
                    {k: p[ix] for k, p in bank.items()},
                    tests,
                    np.ones(len(ix)),
                    task=task,
                )

            tests = [(k, "rescue") for k in ("direct", "inferred", "duel", "still", "prior", "wrong")] + [
                ("ledger", "inferred"),
                ("direct", "same"),
                ("direct", "half"),
            ]
            tests.extend(
                [(key, "rescue") for key in ("shrink", "compact", "victim", "attacker", "old_mates", "old_victim")]
                + [("rescue", "beyond"), ("direct", "beyond")]
            )
            tests.extend(
                [(key, "beyond") for key in ("rest_base", "separate", "extra_wrong", "shrink")] + [("refit", "rescue")]
            )
            report(score, "win", t["win"], tests)
            for col, name in enumerate(("victim", "attacker", "helper", "trade")):
                report(
                    {k: p[:, col] for k, p in pred.items()},
                    name,
                    labels[:, col],
                    [(k, "rescue") for k in ("still", "prior", "wrong")],
                )
    pd.DataFrame(rows).to_csv(OUT / "garnetvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
