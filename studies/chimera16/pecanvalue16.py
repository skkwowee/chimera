"""Pecan. Do the same opposing players repeat an early damaging exchange?

Fixed before fitting: primary strict development Sumac Average plus Repeat
vs unchanged Average on every preplant pause, each equally weighted.
Generate one logit shift at 10s and carry it through the round. No update
for the three rounds missing that pause. No adjustment if there is no
same-side history. Clip to original flow bounds. No calibration or fitting
uses a held forecast. Later pauses use no later recurrences or outcomes.
Controls and mechanism diagnostics are secondary. These series were used
extensively for prior development. No independent validation or reserve.

Each living T-CT pair at ten seconds gives a three-way label for the
next ten seconds. Use the first logged opposing firearm HP loss between
those two, with same-tick bilateral ties classed as no unique initiator.
A short round stays eligible. Each pair counts at most once per round.
This is not the first contact of the match, nor necessarily a visible duel.

Within each strict fold (both teams, event, map excluded), fit logistic
ridge for pair occurrence and T first given occurrence. Base uses current
and recent position, aim, possible sight, HP, weapon, smoke, anonymous
event proximity flags and completed team trends. Repeat adds the same
pair's earlier exchanges, weighted by similarity of the two positions
at ten seconds. Similarity at distance d is 1/(1+(d/450)^2) per player.
Track both participants' involvement with other opponents as well.
Look back at most four earlier completed rounds within demo and side
block. Rotate cycles historical actions within each team but retains
geometric similarity. Lag omits the last round. Flat ignores similarity.
None of these inputs identify what a player noticed or intended.

Estimate the win logit value of summed signed contacts (T first +1,
CT first -1) on training rounds using current roster and early team
trends, together with absolute count. Apply only the price times change
in expected signed contact sum, clipping the shift to +/-0.10 log odds.
All inputs at 10s or earlier except past-round and training labels.
Review weights series, rounds then pauses equally. Pair Brier sums over
three classes, averaging over eligible pairs. Series bootstrap intervals
hold predictions fixed and exclude refit and selection uncertainty.

After the primary null, two descriptive diagnostics. Seen means the
same two opponents exchanged untied gun damage in that window in any
of four previous same-side rounds. Near uses summed similarity over
eligible prior rounds >=.5. Meeting compares current positions with
the most recent such exchange round at 10s. Both, one or neither
player is within 450 units of their own earlier 10s position. Same
counts repeated damage direction. No current outcome filters.

Matched is a retrospective follow-up. Restrict to both players returning
within 450 units. Match each previously linked pair to one with no
earlier link in the window, using the same demo, same lag, both players
returning and no later donor round. Minimize summed absolute difference
in held Base probabilities of a contact at current and prior opening.
Caliper also requires at most two probability points difference each.
Donors can repeat. Excess = target minus donor recurrence net of their
Base probability difference. Intervals resample series. Same-round team
contacts can be dependent and other contextual differences may persist.

Movement uses three successive rounds in the same demo and side block,
with the entire focal side present at 10s each time. At the center
round in seconds (10,20], classify each player by receiving gun HP
before dealing it, dealing first or neither. Drop ties. For each
player compare displacement >450 in 3D relative to their center-round
10s position, next minus previous round. Subtract the average change
of the other four teammates. Stable requires the player's 3000-unit
equipment tier unchanged across all three. Steps and Gun indicate an
unmatched in-range opponent emission bin in the last second through 10s
at 1100/2000 units respectively. Steps excludes Gun. Unknowns can count
as neither. Do not infer hearing, avoidance or a causal response.
The triple requirement selects continuing games and surviving players.
Movement intervals are whole-series bootstrap ranges of net shift,
not win effects. Never feed this diagnostic back into predictions.
"""

import numpy as np
import pandas as pd
from aldernet16 import folds
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from irokobank16 import BANK
from jarrahvalue16 import logistic, odds
from larchearly16 import LINK
from order16 import weights
from reefgrid16 import read as roster
from rotateroute16 import bootstrap
from scipy.special import expit
from sumacbuy16 import evaluate
from sumaccal16 import stream


def data(d, h):
    with np.load(BANK) as t:
        r = t["r"]
        live = t["live"]
        frame = d.iloc[r].reset_index(drop=True)
        g = stream(frame, live)
        first = g["first"]
        inv = g["group"]
        sample = frame.iloc[first].reset_index(drop=True)
        ok = sample.seconds.to_numpy() == 10
        rounds = sample["round"].to_numpy()
        ref = t["g"][first]
        start = t["clock"][first]
        simple = t["roster"][first].astype(float)
        # t["state"] is indexed by T victim then CT opponent.
        state = t["state"][first, :5]
        heads = t["heard"][first].any(3).astype(float)
        act = t["action"][first]
    assert ok.sum() == 1808 and len(ok) == 1811
    n = len(first)
    np.testing.assert_array_equal(
        d.iloc[ref][["series", "demo", "round"]].to_numpy(), sample[["series", "demo", "round"]].to_numpy()
    )
    with np.load(OUT / "popfire-local.npz") as t:
        e = t["events"]
    _, _, i, j, gun, kind, hp = e.T
    good = (gun == 1) & (kind == 0) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    key, t, i, j = e[good, :4].T
    event = pd.Index(ref).get_indexer(key)
    assert (event >= 0).all()
    age = t - start[event]
    hit = (age > 0) & (age <= 640) & ok[event]
    incoming = np.full((n, 10), np.inf)
    outgoing = np.full_like(incoming, np.inf)
    np.minimum.at(incoming, (event[hit], j[hit]), age[hit])
    np.minimum.at(outgoing, (event[hit], i[hit]), age[hit])
    tick = np.full((n, 5, 5, 2), np.inf)
    np.minimum.at(tick, (event[hit], np.minimum(i, j)[hit], np.maximum(i, j)[hit] - 5, i[hit] // 5), age[hit])
    p, q = tick.transpose(3, 0, 1, 2)
    signed = (p < q).astype(float) - (q < p)
    opened = live[first]
    eligible = ok[:, None, None] & opened[:, :5, None] & opened[:, None, 5:]
    # A late credited bullet from an already dead shooter does not create eligibility.
    signed *= eligible
    body = h[r[first], -1]
    xyz = body[:, :, :3].astype(float)
    gear = (body[:, :, 7] * opened).reshape(n, 2, 5).sum(2) / 25000
    demo = sample.groupby(["series", "demo"], sort=False).ngroup().to_numpy()
    phase = np.where(rounds <= 24, (rounds - 1) // 12, 2 + (rounds - 25) // 3)
    player = roster()[r[first]]
    earlier = []
    for delta in range(1, 6):
        old = np.maximum(0, np.arange(n) - delta)
        valid = ok & ok[old] & (demo == demo[old]) & (rounds - rounds[old] == delta) & (phase == phase[old])
        assert (player[valid] == player[old[valid]]).all()
        assert (start[valid] > start[old[valid]] + 640).all()
        earlier.append((old, valid))
    y = sample.win.to_numpy().astype(float)
    count = np.abs(signed).sum((1, 2))
    direction = signed.sum((1, 2))
    stats = np.c_[np.ones(n), 2 * y - 1, gear[:, 0] - gear[:, 1], count, direction]
    trends = sum(stats[old] * valid[:, None] for old, valid in earlier[:4]) / 4
    context = np.c_[gear, simple[:, 3:5], trends]

    def pair(*args):
        return np.stack(np.broadcast_arrays(*args), axis=-1)

    shots = act[:, :, [0, 4]].sum(2) > 0
    steps = heads[:, :, 0]
    pulse = heads[:, :, 1]
    now = np.linalg.norm(xyz[:, :5, None] - xyz[:, None, 5:], axis=3)
    before = h[r[first], -3, :, :3]
    close = (np.linalg.norm(before[:, :5, None] - before[:, None, 5:], axis=3) - now) / 400
    extra = pair(
        now,
        close,
        shots[:, :5, None],
        shots[:, None, 5:],
        steps[:, :5, None],
        steps[:, None, 5:],
        pulse[:, :5, None],
        pulse[:, None, 5:],
    )
    state = state[..., [0, 2, 3, 4, 5, 6, 9, 10, 13, 15, 16, 17, 18, 19, 20, 21]]
    base = np.concatenate([state, extra, np.broadcast_to(context[:, None, None], (n, 5, 5, context.shape[1]))], axis=3)
    assert np.isfinite(base).all()
    print(
        "openings, pairs, unique, ties",
        ok.sum(),
        eligible.sum(),
        count.sum(),
        (np.isfinite(p) & (p == q) & eligible).sum(),
        flush=True,
    )
    return dict(
        incoming=incoming,
        outgoing=outgoing,
        steps=steps > 0,
        pulse=pulse > 0,
        tier=body[:, :, 7] >= 3000,
        r=r,
        live=live,
        first=first,
        inv=inv,
        frame=frame,
        ok=ok,
        signed=signed,
        eligible=eligible,
        earlier=earlier,
        xyz=xyz,
        y=y,
        count=count,
        direction=direction,
        available=trends[:, 0] > 0,
        body=np.c_[simple, gear, trends],
        base=base,
    )


def histories(z, name):
    xyz = z["xyz"]
    signed = z["signed"]
    n = len(signed)
    design = np.zeros((n, 5, 5, 7))
    for old, valid in z["earlier"][1:] if name == "lag" else z["earlier"][:4]:
        freq = np.abs(signed[old])
        value = signed[old]
        if name == "rotate":
            freq = np.roll(freq, (1, 1), axis=(1, 2))
            value = np.roll(value, (1, 1), axis=(1, 2))
        sim = 1 / (1 + ((xyz - xyz[old]) ** 2).sum(2) / 450**2)
        if name == "flat":
            sim = np.ones_like(sim)
        a = sim[:, :5, None] * valid[:, None, None]
        b = sim[:, None, 5:] * valid[:, None, None]
        w = a * b * z["eligible"][old]
        block = [
            w,
            w * freq,
            w * value,
            a * freq.sum(2, keepdims=True),
            a * value.sum(2, keepdims=True),
            b * freq.sum(1, keepdims=True),
            b * value.sum(1, keepdims=True),
        ]
        design += np.stack(np.broadcast_arrays(*block), axis=3)
    assert (design[z["first"] == 0] == 0).all()
    return design


def binary(x, y, test, penalty):
    # Penalized IRLS. The intercept is free and starts at training prevalence.
    x = np.c_[np.ones(len(x)), x]
    reg = np.eye(x.shape[1]) * penalty
    reg[0, 0] = 0.0
    b = np.zeros(x.shape[1])
    b[0] = odds(y.mean())
    eta = x @ b

    def objective(u, score):
        return np.logaddexp(0.0, score).sum() - y @ score + 0.5 * u @ reg @ u

    for _ in range(30):
        p = expit(eta)
        grad = x.T @ (p - y) + reg @ b
        hessian = (x.T * (p * (1 - p))) @ x + reg
        step = np.linalg.solve(hessian, grad)
        if step @ grad < 1.0e-8:
            break
        old = objective(b, eta)
        advance = x @ step
        alpha = 1.0
        while objective(b - alpha * step, eta - alpha * advance) > old:
            alpha *= 0.5
            assert alpha > 1.0e-8
        b -= alpha * step
        eta -= alpha * advance
    else:
        raise RuntimeError("IRLS convergence")
    return expit(b[0] + test @ b[1:])


def fit(d, z):
    first = z["first"]
    valid = z["eligible"]
    r = z["r"]
    ids = np.where(valid)[0]
    signed = z["signed"][valid]
    contact = np.abs(signed)
    assert len(ids) == valid.sum()
    base = z["base"][valid]
    available = z["available"]
    hist = {key: histories(z, key)[valid] for key in ["repeat", "rotate", "lag", "flat"]}
    prob = {k: np.full((len(ids), 3), np.nan) for k in ("base", *hist)}
    mult = np.zeros(len(first))
    actual = np.c_[z["direction"], z["count"]]
    for train, test in zip(*folds(d, r, "strict"), strict=True):
        for mask in (train, test):
            np.testing.assert_array_equal(mask[first][z["inv"]], mask)
        use = train[first] & z["ok"]
        hold = test[first] & z["ok"]
        a = design(z["body"], use)
        coefs = logistic(a[use], actual[use], z["y"][use])
        mult[hold] = coefs[-2]
        tr = use[ids]
        te = hold[ids]
        early = tr & (contact > 0)
        if not te.any():
            continue
        body = design(base, tr)
        for key, q in prob.items():
            u = body if key == "base" else np.c_[body, design(hist[key], tr)]
            v = u[te]
            p = binary(u[tr], contact[tr], v, 100.0)
            first_t = binary(u[early], (signed[early] > 0).astype(float), v, 30.0)
            q[te] = np.c_[1 - p, p * first_t, p * (1 - first_t)]
    delta = {}
    for k, q in prob.items():
        np.testing.assert_allclose(q.sum(1), 1.0)
        assert (q >= 0).all()
        e = q[:, 1:] - prob["base"][:, 1:]
        signal = np.bincount(ids, e[:, 0] - e[:, 1], minlength=len(first))
        delta[k] = np.where(available, np.clip(mult * signal, -0.10, 0.10), 0.0)
    out = np.eye(3)[np.where(signed == 0, 0, np.where(signed > 0, 1, 2))]
    return prob, delta, out, ids


def matched(rows, z, prob):
    """Same-demo and same-lag matched controls, no future donor rounds."""
    observed = z["signed"]
    idx = z["eligible"]
    risk = np.zeros_like(observed)
    risk[idx] = 1 - prob["base"][:, 0]
    series = pd.factorize(z["frame"].series.iloc[z["first"]])[0]
    sid = z["frame"].iloc[z["first"]].groupby(["series", "demo"], sort=False).ngroup().to_numpy()
    previous = np.zeros(observed.shape, int)
    for lag, (old, valid) in enumerate(z["earlier"][:4], 1):
        first = valid[:, None, None] & (previous == 0) & (observed[old] != 0)
        previous[first] = lag
    eligible = 0
    collect = []
    for lag, (old, valid) in enumerate(z["earlier"][:4], 1):
        returned = np.linalg.norm(z["xyz"] - z["xyz"][old], axis=2) <= 450
        pool = idx & idx[old] & valid[:, None, None] & returned[:, :5, None] & returned[:, None, 5:]
        target = pool & (previous == lag)
        eligible += target.sum()
        b, u, v = np.where(pool & (previous == 0))
        for a, i, j in zip(*np.where(target), strict=True):
            # Use only the present or past of this same demo. Current
            # outcome does not decide availability, donor selection or weight.
            options = np.flatnonzero((sid[b] == sid[a]) & (b <= a))
            if not len(options):
                continue
            dist_now = np.abs(risk[b, u, v] - risk[a, i, j])
            dist_old = np.abs(risk[old[b], u, v] - risk[old[a], i, j])
            rank = options[np.argmin((dist_now + dist_old)[options])]
            r, k, l = b[rank], u[rank], v[rank]
            collect.append(
                [
                    series[a],
                    abs(observed[a, i, j]),
                    abs(observed[r, k, l]),
                    risk[a, i, j],
                    risk[r, k, l],
                    risk[old[a], i, j],
                    risk[old[r], k, l],
                    dist_now[rank],
                    dist_old[rank],
                    r * 25 + k * 5 + l,
                ]
            )
    data = np.asarray(collect)
    assert len(data)
    for scope, sel in dict(all=np.ones(len(data), bool), caliper=(data[:, 7:9] <= 0.02).all(1)).items():
        code, x, y, p, q, a, b, _, _, row = data[sel].T
        g = pd.factorize(code)[0]
        m = g.max() + 1
        draw = np.random.default_rng(16153).multinomial(m, np.full(m, 1.0 / m), size=5000)
        diff = x - y - p + q
        delta = (draw @ np.bincount(g, diff)) / (draw @ np.bincount(g))
        rows.append(
            dict(
                split="strict",
                task="matched",
                policy="pair",
                scope=scope,
                n=len(x),
                series=m,
                hits=x.sum(),
                other_hits=y.sum(),
                available=eligible,
                distinct=len(np.unique(row)),
                obs=x.mean(),
                other=y.mean(),
                mean=p.mean(),
                other_mean=q.mean(),
                prior=a.mean(),
                other_prior=b.mean(),
                excess=diff.mean(),
                low=np.quantile(delta, 0.025),
                high=np.quantile(delta, 0.975),
            )
        )


def mechanism(rows, z, prob, out):
    """Evaluate current recurrence after the latest prior pair exchange."""
    prior = np.zeros_like(z["signed"])
    proximity = np.zeros_like(prior)
    for old, valid in z["earlier"][:4]:
        use = valid[:, None, None] & (prior == 0) & (z["signed"][old] != 0)
        prior[use] = z["signed"][old][use]
        close = np.linalg.norm(z["xyz"] - z["xyz"][old], axis=2) <= 450
        proximity[use] = (close[:, :5, None].astype(int) + close[:, None, 5:])[use]
    pair = z["eligible"]
    key = prior[pair]
    near = proximity[pair]
    sign = out[:, 1] - out[:, 2]
    for name, sel in dict(
        no_prior=key == 0,
        seen=key != 0,
        both=(key != 0) & (near == 2),
        one=(key != 0) & (near == 1),
        neither=(key != 0) & (near == 0),
    ).items():
        happened = sel & (sign != 0)
        rows.append(
            dict(
                split="strict",
                policy="pair",
                task="meeting",
                scope=name,
                n=sel.sum(),
                hits=happened.sum(),
                same=(happened & (sign == key)).sum() if name != "no_prior" else np.nan,
                base_mean=(1 - prob["base"][sel, 0]).mean(),
                mean=(1 - prob["repeat"][sel, 0]).mean(),
                obs=happened.sum() / sel.sum(),
            )
        )


def adaptation(rows, z):
    """Descriptive only. Previous and next occasions are never prediction inputs."""
    prev, valid = z["earlier"][0]
    n = len(prev)
    after = np.minimum(n - 1, np.arange(n) + 1)
    valid = valid & valid[after] & (after > np.arange(n))
    frame = z["frame"].iloc[z["first"]].reset_index(drop=True)
    series = pd.factorize(frame.series)[0]
    m = series.max() + 1
    reps = np.random.default_rng(143).multinomial(m, np.ones(m) / m, size=5000)
    incoming = z["incoming"]
    outgoing = z["outgoing"]
    received = incoming < outgoing
    initiated = outgoing < incoming
    none = ~np.isfinite(incoming) & ~np.isfinite(outgoing)
    role = {"received": received, "dealt": initiated, "none": none}
    xyz = z["xyz"]
    before = np.linalg.norm(xyz[prev] - xyz, axis=2)
    future = np.linalg.norm(xyz[after] - xyz, axis=2)
    advance = (future > 450).astype(float) - (before > 450)
    group = advance.reshape(n, 2, 5).sum(2)
    peer = (np.repeat(group, 5, axis=1) - advance) / 4
    live = z["live"][z["first"]]
    whole = (live & live[prev] & live[after]).reshape(n, 2, 5).all(2)
    use = np.repeat(whole, 5, axis=1) & valid[:, None]
    tier = z["tier"]
    stable = (tier == tier[prev]) & (tier == tier[after])
    masks = dict(
        all=use,
        stable=use & stable,
        attack=use & (np.arange(10) < 5),
        defend=use & (np.arange(10) >= 5),
        steps=use & z["steps"] & ~z["pulse"],
        gun=use & z["pulse"],
        neither=use & ~z["steps"] & ~z["pulse"],
    )

    def by_series(mask, v=None):
        r, k = np.where(mask)
        return np.bincount(series[r], v[r, k] if v is not None else None, minlength=m)

    for scope, mask in masks.items():
        bank = {}
        for name, actor in role.items():
            sel = actor & mask
            if not sel.any():
                continue
            mass = by_series(sel)
            net = by_series(sel, advance - peer)
            den = reps @ mass
            samples = (reps @ net)[den > 0] / den[den > 0]
            obs = net.sum() / mass.sum()
            if den.min() > 0:
                bank[name] = (samples, obs)
            rows.append(
                dict(
                    split="strict",
                    task="movement",
                    scope=scope,
                    policy="triple",
                    model=name,
                    n=sel.sum(),
                    series=(mass > 0).sum(),
                    before=(before[sel] > 450).mean(),
                    after=(future[sel] > 450).mean(),
                    peer_shift=peer[sel].mean(),
                    net_shift=obs,
                    low=np.quantile(samples, 0.025),
                    high=np.quantile(samples, 0.975),
                )
            )
        if "dealt" in bank and "received" in bank:
            diff = bank["received"][0] - bank["dealt"][0]
            rows.append(
                dict(
                    split="strict",
                    task="movement",
                    scope=scope,
                    policy="triple",
                    model="received_minus_dealt",
                    n=((received | initiated) & mask).sum(),
                    net_shift=bank["received"][1] - bank["dealt"][1],
                    low=np.quantile(diff, 0.025),
                    high=np.quantile(diff, 0.975),
                )
            )


def record(d, z, prob, delta, out, ids):
    rows = []
    mechanism(rows, z, prob, out)
    matched(rows, z, prob)
    adaptation(rows, z)
    first = z["first"]
    inv = z["inv"]
    r = z["r"]
    frame = z["frame"]
    sample = frame.iloc[first].reset_index(drop=True)
    n = len(first)
    counts = np.bincount(ids, minlength=n)
    prior = histories(z, "repeat")[z["eligible"]]
    for task, pairmask in (("pair", np.ones(len(ids), bool)), ("seen", prior[:, 1] > 0), ("near", prior[:, 0] >= 0.5)):
        if not pairmask.any():
            continue
        ci = bootstrap(d, r[first][ids[pairmask]])
        for ref in ("base", "lag", "rotate", "flat"):
            q = prob["repeat"][pairmask]
            p = prob[ref][pairmask]
            y = out[pairmask]
            base = ((p - y) ** 2).sum(1)
            score = ((q - y) ** 2).sum(1)
            rows.append(
                dict(
                    split="strict",
                    policy="pair",
                    task=task,
                    scope="all",
                    ref=ref,
                    model="repeat",
                    n=len(y),
                    base=base.mean(),
                    score=score.mean(),
                    base_mean=(1 - p[:, 0]).mean(),
                    mean=(1 - q[:, 0]).mean(),
                    obs=(1 - y[:, 0]).mean(),
                    **ci(base - score),
                )
            )
            print(task, ref, len(y), round(base.mean(), 8), round(score.mean(), 8), flush=True)
    y = frame.win.to_numpy()
    for policy in ("clock", "review"):
        (anchor,) = load(f"sumacblend-strict-{policy}", r, "average")
        (flow,) = load(f"yarnflow-strict-{policy}", r, "relay_none")
        bounds = flow @ LINK
        bank = dict(base=anchor)
        for k, v in delta.items():
            if k == "base":
                continue
            bank[k] = np.where(
                v[inv] == 0, anchor, np.clip(expit(odds(anchor) + v[inv]), bounds[:, 3], 1 - bounds[:, 2])
            )
            np.testing.assert_array_equal(bank[k][~z["available"][inv]], anchor[~z["available"][inv]])
        tests = [(ref, "repeat") for ref in ("base", "lag", "rotate", "flat")]
        cohorts = dict(
            all=np.arange(len(r)),
            open=first[z["ok"]],
            history=first[z["available"]],
            regulation_early=first[z["ok"] & (sample["round"].to_numpy() <= 12)],
        )
        for scope, ix in cohorts.items():
            f = frame.iloc[ix].reset_index(drop=True)
            w = weights(f) if policy == "review" else np.ones(len(f))
            evaluate(rows, "strict", policy, scope, f, y[ix], {k: v[ix] for k, v in bank.items()}, tests, w)
            for rec in rows[-len(tests) :]:
                diff = bank["repeat"][ix] - bank[rec["ref"]][ix]
                rec["rms"] = np.sqrt(np.average(diff**2, weights=w))
                if scope == "all" or rec["ref"] == "base":
                    print(
                        policy,
                        scope,
                        rec["ref"],
                        *(round(rec[k], 7) for k in ("base", "score", "gain", "low", "high", "rms")),
                        flush=True,
                    )
    assert counts.sum() == z["eligible"].sum()
    return rows


def main():
    d, h = development()[:2]
    z = data(d, h)
    rows = record(d, z, *fit(d, z))
    table = pd.DataFrame(rows)
    for key in (
        "n",
        "rounds",
        "series",
        "up",
        "demo_up",
        "demos",
        "changed",
        "changed_rounds",
        "hits",
        "same",
        "improved",
        "other_hits",
        "available",
        "distinct",
    ):
        table[key] = table[key].astype("Int64")
    table.to_csv(OUT / "pecanvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
