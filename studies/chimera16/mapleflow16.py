"""Maple. Earlier same-demo routes at development preplant clocks.

Frozen forecasts. For each pause only earlier completed rounds from
that demo are eligible for memory. Time is seconds from freeze end.
Similarity compares living players on the same game side across rounds.
Take a Gaussian of RMS position difference now and two seconds earlier.
Use sigma 320 game units and double vertical differences. Each current
player may match any earlier teammate on that side, with replacement.
The highest match is that player's similarity to an earlier round.

Route considers rounds 13 through 16. It scores earlier rounds on the
opposite assignment of clubs that reached the same preplant clock. The
weight is the lower of T and CT mean similarity among current survivors.
Average earlier wins minus .5 of the club currently on T with one neutral
pseudo-observation. Halve this estimate, scale by 4p(1-p), add to
Juniperblend soft_center p and clip to existing resolution bounds. Audit
recomputes this separately in chronological order. Timing drops geometry,
Score uses all first-half rounds, both at .3 instead of .5. Time_full and
No_path retain .5. Neutral follows game side instead of club. Peers and
Slots match a shifted or identical anonymous side slot instead of nearest.
Prior and Pose use single poses. Past and Later change clocks in earlier
rounds by -5 and +5 seconds respectively. No observation from later in
the current round enters any forecast. Ended rounds and dropped clocks
limit comparisons. In particular, all demos reach only through round 14.

Separately, Actor sums player similarity over earlier rounds at the
same clock on either assignment, divided by eligible count plus two.
Multiply Shoal Team first gun kill (5s) or hit (3s) probabilities by
exp(-.7 times the potential shooter's similarity) and normalize to keep
the original total probability of a unique first link. This is anonymous
route prevalence, not proof of familiarity or a team's intentions.
Within subtracts the current side mean, Other moves each individual
score to another living slot if possible. Pairs keeps original direction
given each pair and Side keeps original pair masses. Given_pair scores
T winning the observed pair conditional on a qualifying event, a
diagnostic only. First_route compares previous and updated forecasts
of route prevalence to actual first shooters. Reprice adds .09 times
the sum of shifts in predicted T minus CT first-event probability for
kills and hits, with the same scaling and clipping. Assign and Direct
use Pairs and Side instead. Novel adds .05 times CT minus T mean
prevalence. The outcome labels never enter a fit, and the probes use
the same frozen held panels. No causal interpretation.

Gain is reduction in Brier. Clock weights pauses equally and Review
balances series then rounds and clocks within each scope. First_route
retains all-panel Review weights renormalized on eligible events.
Development panels overlap. Thousands of tactical and phase combinations
were explored on these panels. Series intervals hold forecasts fixed
and ignore selection. No independent validation claim."""

import numpy as np
import pandas as pd
from birchflow16 import load
from history16 import OUT
from islegrid16 import SPLITS, I, J
from larchearly16 import LINK
from lindenflow16 import prepare
from order16 import weights
from reefgrid16 import read as roster
from tarnearly16 import compare
from zephyrflow16 import calibrate


def data():
    z = prepare()
    n = len(z["r"])
    z["n"] = n
    d = z["h"]
    z["rd"] = d["round"].to_numpy()
    z["demo"] = d.groupby(["series", "demo"]).ngroup().to_numpy()
    z["ids"] = roster()[z["r"]]
    np.testing.assert_array_equal(z["ids"] % 5, np.broadcast_to(np.arange(10) % 5, (n, 10)))
    z["score"] = d.win.to_numpy()
    z["starts"] = np.repeat(z["start"].reshape(n, 2, 5).sum(2), 5, 1)
    assert d.groupby(["series", "demo", "round"]).win.nunique().max() == 1
    target = load("islegrid", z["r"], "pos")[0][:, :2]
    z["target"] = np.eye(51, dtype="f")[target][:, :, :50]
    return z


def edges(z, lag=0):
    now = z["time"]
    rd = z["rd"]
    # Key only by anonymous demo, integer round and historical pause.
    lookup = np.full((z["demo"].max() + 1, rd.max() + 1, now.max() + 6), -1, int)
    lookup[z["demo"], rd, now] = np.arange(len(rd))
    assert (lookup >= 0).sum() == len(rd)
    older = np.arange(1, rd.max() + 1)[None, :]
    prev = lookup[z["demo"][:, None], older, (now + lag)[:, None]]
    a, j = np.where((prev >= 0) & (rd[:, None] > older))
    b = prev[a, j]
    assert (rd[a] > rd[b]).all() and (z["demo"][a] == z["demo"][b]).all()
    assert np.array_equal(now[b] - lag, now[a])
    for _, te in z["flags"].values():
        assert np.array_equal(te[:, a], te[:, b])
    return a, b


def dist(z, a, b, key="now"):
    n = len(a)
    p = z[key][:, :, :3].reshape(-1, 2, 5, 3).copy()
    p[:, :, :, 2] *= 2
    dst = np.zeros((n, 2, 5, 5), "f")
    for k in range(3):
        dst += (p[a, :, :, None, k] - p[b, :, None, :, k]) ** 2
    return dst


def kernel(z, a, b, width=320, mode="both"):
    q = dist(z, a, b, "now") if mode != "old" else dist(z, a, b, "prior")
    if mode == "both":
        q = (q + dist(z, a, b, "prior")) * 0.5
    near = np.exp(-q / (2.0 * width**2))
    mask = z["live"].reshape(-1, 2, 5)
    near *= mask[a, :, :, None] & mask[b, :, None, :]
    return near


def accum(n, a, v):
    return np.bincount(a, v, minlength=n)


def profiles(z, lag=0, width=320, mode="both"):
    a, b = edges(z, lag)
    n = z["n"]
    q = kernel(z, a, b, width, mode)
    same = z["ids"][a, 0] == z["ids"][b, 0]
    gap = z["rd"][a] - z["rd"][b]
    valid = z["live"][a].reshape(-1, 2, 5)
    nside = valid.sum(2).clip(1)
    y = z["score"][b] - 0.5
    close = q.max(3)
    near = close.sum(2) / nside
    exact = q.diagonal(axis1=2, axis2=3).sum(2) / nside
    peer = np.take_along_axis(q, z["peer"][b].reshape(-1, 2, 5, 1) % 5, 3)[:, :, :, 0].sum(2) / nside
    full = z["count"].min(1) == 5
    loc = near.mean(1)
    tight = near.min(1)
    sign = np.where(same, 1, -1)

    def weight(w, label=y * sign):
        return accum(n, a, w * label) / (accum(n, a, w) + 1)

    both = peer.mean(1)
    matched = exact.mean(1)

    def collapse(w):
        return np.stack([np.bincount(a, x, minlength=n) for x in w.T], 1)

    def freq(flag, w):
        return collapse(flag[:, None] * w.reshape(-1, 10)) / (2 + accum(n, a, flag))[:, None]

    freq_out = {"freq": freq(np.ones(len(a)), close)}
    if lag == 0 and mode == "both" and width == 320:
        slot = q.diagonal(axis1=2, axis2=3)
        freq_out.update(
            role=freq(same, slot),
            team=freq(same, close),
            rival=freq(~same, close),
            recent=freq(gap <= 3, close),
            before=freq(gap > 3, close),
        )
        z["route_table"] = freq_out
    return dict(
        **freq_out,
        clock_swap=weight((~same).astype(float)),
        prior_t=weight(near[:, 0] * (~same)),
        prior_ct=weight(near[:, 1] * (~same)),
        peer_swap=weight(both * (~same)),
        slot_swap=weight(matched * (~same)),
        align=weight(tight * (~same), y),
        team_swap=weight(loc * (~same)),
        hot=weight(tight * (~same) * full[b]),
        cost_swap=weight(tight * (~same) * np.exp(-0.5 * np.square(z["starts"][a, ::5] - z["starts"][b, ::5]).sum(1))),
        route=weight(tight),
        same=weight(tight * same),
        swapped=weight(tight * ~same),
        clock=weight(np.ones_like(loc)),
    )


def forms(z):
    n = z["n"]
    d = z["h"]
    rd = z["rd"]
    f = d.groupby(["series", "demo", "round"]).indices
    first = np.sort([x[np.argmin(z["time"][x])] for x in f.values()])
    keys = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    idx = np.zeros(len(first), int)
    idx[keys[first]] = first
    starts = idx[keys]
    past = (z["demo"][first, None] == z["demo"][first]) & (rd[first, None] > rd[first])
    oi, oj = np.where(past)
    a, b = first[oi], first[oj]
    same = z["ids"][a, 0] == z["ids"][b, 0]
    label = (z["score"][b] - 0.5) * np.where(same, 1, -1)

    def total(v):
        return accum(n, a, v)[starts]

    lead = total(2 * label)
    size = total(np.ones(len(a)))
    np.testing.assert_equal(size, rd - 1)
    close = (size + abs(lead)) < 24

    def adj(w):
        return total(label * w) / (1 + total(w))

    out = dict(plain=adj(np.ones_like(a)), form=adj(rd[b] <= 12))
    return out, lead, close, starts


def audit(z, delta):
    # Recompute route by walking the first 16 rounds and storing only finished
    # rounds in the lookup. No positions from a subsequent round enter.
    expected = np.zeros(len(delta))
    rd = z["rd"]
    cutoff = z["time"]
    xyz = np.concatenate([z["now"][:, :, :3], z["prior"][:, :, :3]], 2)
    xyz[:, :, 2::3] *= 2
    poses = xyz.reshape(-1, 2, 5, 6)
    active = z["live"].reshape(-1, 2, 5)
    for ix in z["h"].groupby(["series", "demo"]).indices.values():
        past = {}
        for current in range(1, 17):
            clock = ix[rd[ix] == current]
            if current <= 12:
                for j in clock:
                    past.setdefault(cutoff[j], []).append(j)
            else:
                for j in clock:
                    if cutoff[j] not in past:
                        continue
                    b = np.array(past[cutoff[j]])
                    if (z["ids"][j, 0] == z["ids"][b, 0]).any():
                        raise AssertionError("no side change")
                    sq = np.square(poses[j, :, :, None, :] - poses[b, :, None, :, :]).sum(-1)
                    similarity = np.exp(-sq / (4 * 320**2)) * active[b, :, None, :]
                    m = (similarity.max(3) * active[j]).sum(2) / active[j].sum(1).clip(1)
                    w = m.min(1)
                    expected[j] = 0.5 * (w @ (0.5 - z["score"][b])) / (1 + w.sum())
    np.testing.assert_allclose(expected, delta, atol=1e-7)


def changes(z):
    rd = z["rd"]
    score, lead, close, starts = forms(z)
    x = profiles(z)
    front = (rd >= 13) & (rd <= 16)
    mid = (rd >= 13) & (rd <= 18)
    late = (rd >= 19) & (rd <= 24)
    through = (rd >= 13) & (rd <= 24)
    aligned = x["swapped"]
    gate = 0.5 * front
    answer = dict(
        route=gate * aligned,
        mid=0.4 * mid * x["route"],
        wide=0.4 * mid * aligned,
        timing=0.3 * front * x["clock_swap"],
        time_full=gate * x["clock_swap"],
        clock_all=0.3 * front * x["clock"],
        score=0.3 * front * score["form"],
        club=0.3 * front * score["plain"],
        no_path=gate * score["form"],
        neutral=gate * x["align"],
        nearby=gate * x["route"],
        current_side=gate * x["same"],
        weighted=gate * x["team_swap"],
        peers=gate * x["peer_swap"],
        slots=gate * x["slot_swap"],
        by_t=gate * x["prior_t"],
        by_ct=gate * x["prior_ct"],
        cost=gate * x["cost_swap"],
        complete=gate * x["hot"],
        late=0.5 * late * aligned,
        all_second=0.5 * through * aligned,
        first=gate * aligned[starts],
        discount=0.25 * front * aligned,
        heavy=0.75 * front * aligned,
        tapered=np.where(through, np.clip((19 - rd) / 4, 0, 1) * 0.5, 0) * aligned,
        early_four=0.5 * ((rd >= 5) & (rd <= 8)) * x["same"],
        bonus=0.5 * through * (abs(lead) < 6) * score["plain"],
        safe=0.5 * front * close * aligned,
        to14=0.5 * front * (rd <= 14) * aligned,
        remain=0.5 * through * (rd > 16) * aligned,
    )
    for name, kw in dict(
        past=dict(lag=-5),
        later=dict(lag=5),
        prior=dict(mode="old"),
        pose=dict(mode="now"),
        loose=dict(width=640),
        fine=dict(width=160),
    ).items():
        x2 = profiles(z, **kw)
        answer[name] = gate * x2["swapped"]
        if name in ("past", "later", "prior", "pose"):
            z["route_" + name] = x2["freq"]
    masks = dict(
        front=front,
        prefix=front & (rd <= 14),
        after=front & (rd > 14),
        middle=mid,
        late=late,
        opening=front & (z["time"] == 10),
        balanced=front & (abs(lead) < 6),
        far=front & (abs(lead) >= 6),
        not_point=front & close,
        late_clock=front & (z["time"] >= 40),
        five=front & (z["count"].min(1) == 5),
        omit=front & ~z["h"]["map"].isin(["ancient", "mirage"]).to_numpy(),
    )
    return answer, masks


def win(z, s, adjust, masks, rows, price):
    ix = np.flatnonzero(z["flags"][s][1].any(0))
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    for policy in ("clock", "review"):
        (p,) = load(f"juniperblend-{s}-{policy}", r, "soft_center")
        mass = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
        preds = {k: (p + 4 * p * (1 - p) * q[ix]).clip(mass[:, 3], 1 - mass[:, 2]) for k, q in adjust.items()}
        for k, shift in price.items():
            preds[k] = (p + 4 * p * (1 - p) * shift).clip(mass[:, 3], 1 - mass[:, 2])
            if k in ("novel", "actors", "reprice", "assign", "direct"):
                preds[k + "_route"] = (preds["route"] + 4 * p * (1 - p) * shift).clip(mass[:, 3], 1 - mass[:, 2])
        tests = [("soft_center", k) for k in preds]
        tests.extend([("route", k + "_route") for k in ("novel", "actors", "reprice", "assign", "direct")])
        tests.extend([(k, "route") for k in ("timing", "peers", "score", "slots", "pose", "past", "loose")])
        preds["soft_center"] = p
        np.savez(OUT / f"mapleflow-{s}-{policy}-local.npz", r=r, **preds)
        bank = {k: dict(win=(v - y) ** 2) for k, v in preds.items()}
        w = weights(h) if policy == "review" else np.full(len(y), 1 / len(y))
        stats = {k: calibrate(y, v, w) for k, v in preds.items()}
        first = len(rows)
        compare(rows, s, policy, "all", h, bank, tests, r >= 0)
        for row in rows[first:]:
            row.update(stats[row["model"]])
            row.update({"ref_" + k: v for k, v in stats[row["ref"]].items()})
        if s == "strict":
            for name, sel in masks.items():
                sub = sel[ix]
                if h.series[sub].nunique() < 2:
                    continue
                start = len(rows)
                test = [("soft_center", "route"), ("timing", "route"), ("score", "route")]
                if name == "late":
                    test = [("soft_center", "late"), ("soft_center", "bonus")]
                compare(rows, s, policy, name, h, bank, test, sub)
                for row in rows[start:]:
                    row["rounds"] = len(h.loc[sub, ["series", "demo", "round"]].drop_duplicates())
                    row["demos"] = len(h.loc[sub, ["series", "demo"]].drop_duplicates())


def panel(z, s, rows):
    ix = np.flatnonzero(z["flags"][s][1].any(0))
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    q = {k: v[ix] for k, v in z["route_table"].items()}
    main = q["freq"]
    live = z["live"][ix]
    peer = z["peer"][ix]
    speed = np.linalg.norm(z["motion"][ix], axis=2)

    def average(v):
        return (v * live).reshape(-1, 2, 5).sum(2) / z["count"][ix]

    def team(v):
        return average(v).repeat(5, axis=1)

    rates = team(main)
    take = np.take_along_axis(main, peer, 1)
    freq = dict(
        actor=main,
        other=take,
        mean=rates,
        within=main - rates,
        identity=q["role"],
        team=q["team"],
        rival=q["rival"],
        prev=q["recent"],
        stale=q["before"],
        past=z["route_past"][ix],
        later=z["route_later"][ix],
        pose=z["route_pose"][ix],
        prior=z["route_prior"][ix],
        still=0.2 * np.exp(-speed / 100),
        subtract=main - 0.2 * np.exp(-speed / 100),
    )

    def diff(v):
        a, b = average(v).T
        return b - a

    price = dict(
        novel=0.05 * diff(main),
        recent=0.05 * diff(q["recent"]),
        stale=0.05 * diff(q["before"]),
        faster=0.05 * diff(freq["still"]),
        role=0.05 * diff(q["role"]),
        opponent=0.05 * diff(q["rival"]),
    )
    net = np.zeros(len(ix))
    within = np.zeros_like(net)
    assign = np.zeros_like(net)
    direct = np.zeros_like(net)
    w = weights(h)
    for k, key in enumerate(["p260", "hit260"]):
        p = load(f"shoalnet-{s}-team", r, key)[0].astype(float).reshape(len(r), -1, 50).sum(1)
        y = z["target"][ix, k].astype(float)
        odds = p.sum(1, keepdims=True)
        obs = y.sum(1)
        group = np.where(I < 5, 1.0, -1.0)
        entry = p @ group
        idx = np.arange(len(ix))
        rev = J[:25] * 5 + I[:25]
        obs_pair = y[:, :25] + y[:, rev]
        chosen = obs_pair.argmax(1)
        target = y[:, :25].sum(1)

        def pairloss(v, idx=idx, chosen=chosen, rev=rev, target=target):
            left = v[idx, chosen]
            right = v[idx, rev[chosen]]
            prob = np.divide(left, left + right, out=np.full(len(left), 0.5), where=left + right > 0)
            return dict(given_pair=(prob - target) ** 2)

        def loss(v, y=y, rev=rev):
            d = v - y
            return dict(
                link=(d * d).sum(1),
                pair=((d[:, :25] + d[:, rev]) ** 2).sum(1),
                T=d[:, :25].sum(1) ** 2,
                shooter=((d @ np.eye(10)[I]) ** 2).sum(1),
                victim=((d @ np.eye(10)[J]) ** 2).sum(1),
            )

        bank = {"shoal": loss(p)}
        cond = {"shoal": pairloss(p)}

        def update(v, p=p, odds=odds):
            m = p * np.exp(v)
            return m * odds / m.sum(1, keepdims=True).clip(1e-12)

        for label, x in freq.items():
            u = update(-0.7 * x[:, I])
            bank[label] = loss(u)
            cond[label] = pairloss(u)
            if label == "actor":
                net += u @ group - entry
                total = p[:, :25] + p[:, rev]
                altered = u[:, :25] + u[:, rev]
                mult = np.divide(altered, total, out=np.ones_like(total), where=total > 0)
                both = np.r_[np.arange(25), rev]
                pairs = p.copy()
                pairs[:, both] *= np.tile(mult, (1, 2))
                directed = u.copy()
                directed[:, both] /= np.tile(mult, (1, 2))
                np.testing.assert_allclose(pairs.sum(1), odds.ravel(), atol=1e-8)
                np.testing.assert_allclose(directed[:, :25] + directed[:, rev], total, atol=1e-8)
                bank["pairs"] = loss(pairs)
                bank["side"] = loss(directed)
                cond["pairs"] = pairloss(pairs)
                cond["side"] = pairloss(directed)
                assign += pairs @ group - entry
                direct += directed @ group - entry
            if label == "within":
                within += u @ group - entry
        for label, change in dict(
            victim_only=-0.7 * main[:, J],
            contrast=0.35 * (main[:, J] - main[:, I]),
            same=0.7 * main[:, I],
            half=-0.35 * main[:, I],
            double=-1.4 * main[:, I],
            early=-0.7 * main[:, I] * (h.seconds.to_numpy() <= 25)[:, None],
            late=-0.7 * main[:, I] * (h.seconds.to_numpy() >= 40)[:, None],
        ).items():
            m = update(change)
            bank[label] = loss(m)
            cond[label] = pairloss(m)
        tests = [("shoal", v) for v in bank if v != "shoal"]
        tests.extend([(k, "actor") for k in ("mean", "other", "within", "past", "later", "prior", "still")])
        for policy in ("review", "clock"):
            selected = (
                tests
                if s == "strict" and policy == "review"
                else [
                    (a, b)
                    for a, b in tests
                    if b in ("actor", "other", "mean", "within", "past", "prior", "identity", "pairs", "side")
                    and a == "shoal"
                ]
            )
            compare(rows, s, policy, ("kill", "hit")[k], h, bank, selected, r >= 0)
            compare(rows, s, policy, ("kill", "hit")[k], h, cond, selected, obs > 0)
        if s == "strict":
            # Within each clock, compare forecast and actual familiarity of the first shooter.
            u = update(-0.7 * main[:, I])
            np.testing.assert_allclose(u.sum(1), odds.ravel(), atol=1e-7)
            assert (odds[obs > 0] > 0).all()
            for label, x in dict(actor=main, other=take, mean=rates, within=main - rates).items():
                for name, active in dict(
                    all=r >= 0, early=h.seconds.to_numpy() <= 25, late=h.seconds.to_numpy() >= 40
                ).items():
                    use = active & (obs > 0)
                    idx = np.flatnonzero(use)
                    measured = x[idx][:, I]
                    sw = w[idx] / w[idx].sum()
                    raw = sw @ ((measured * p[idx]).sum(1) / odds[idx, 0].clip(1e-12))
                    emp = sw @ (measured * y[idx]).sum(1)
                    alt = sw @ ((measured * u[idx]).sum(1) / odds[idx, 0].clip(1e-12))
                    rows.append(
                        dict(
                            split=s,
                            policy="review",
                            scope=("kill", "hit")[k] + "_" + name,
                            task="first_route",
                            ref="shoal",
                            model=label,
                            n=len(idx),
                            base=raw,
                            score=alt,
                            rate=emp,
                        )
                    )
    price.update(reprice=0.09 * net, actors=0.09 * within, assign=0.09 * assign, direct=0.09 * direct)
    return price


def analyze():
    z = data()
    rows = []
    adjust, masks = changes(z)
    audit(z, adjust["route"])
    for s in SPLITS:
        price = panel(z, s, rows)
        win(z, s, adjust, masks, rows, price)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "mapleflow.csv", index=False, float_format="%.10f")
    print(
        f.query("scope=='all' and ref=='soft_center' and model=='route'")[
            ["split", "policy", "base", "score", "gain", "series_low", "series_high", "series_up", "ref_ece10", "ece10"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    analyze()
