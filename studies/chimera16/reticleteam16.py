"""Do the other eight players help predict who wins the first gun fight?

Development only. Study the first opposing firearm death within five seconds
at each preplant clock, ignoring earlier non-firearm deaths. Condition only
for evaluation and training on the unordered pair. The features themselves
are generated identically for every possible pair before observing outcomes.
Use volleyfirst16's direction labels, base, fit and held series exclusions.
Inbound describes four other rivals' alignment with the focal player.
Rival describes the focal player's alignment with those rivals. Both omit
the paired opponent. Situation adds route and motion relative to the plant
site favored by current T and bomb positions. Every block is T minus CT.
Wrong assigns the unpaired interactions to a living teammate instead.
Movement and assignment contrasts are exploratory, with fixed-fit series
and event resampling. Other damage before the first kill and death timing
are retrospective diagnostics only. Unconditional rows integrate over the
frozen volleyfirst hazard and pair predictions, including short rounds.
In exposed_dies, count unpaired opponents with loaded guns, no
reload or flash flag, and aim within the specified angle. Near_ray adds
a projected or lateral line, not necessarily an open one now.
Unseen_ray also requires the extra opponent cannot currently see the
target under the sight proxy. Unsignaled excludes recent sight, a step
within the replay radius and shots from the target. Turned denotes
entering the cone since half a second ago. These rows select opposing
pairs without current mutual or one-way potential sight. Compare exactly
one or at least two qualifying other threats to zero for the other
member. Gain here is actual exposed-player death rate minus prediction.
For prospective calls, gain is extra correct direction and pair credit
per round called. Tied first directions use the source fractional credit.
For Brier rows, gain is reference minus model. Positive favors model.
Neither sight estimates nor sound messages imply actual player perception.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from commitstrict16 import compare
from edgejoint16 import reduce
from edgepick16 import read as board
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from volleyfirst16 import features, folds
from volleygrid16 import read


def load():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z, _ = board()
    g, _ = data()
    t = read()
    r = z["r"]
    for q in (g, t):
        np.testing.assert_array_equal(r, q["r"])
    valid = z["valid"]
    np.testing.assert_array_equal(valid, g["live"][:, I] & g["live"][:, J])
    state = features(z, g)["full"]
    a, b = sides(t["edge"])
    y = a.sum(1) > 0
    j = (a + b).argmax(1)
    use = (t["k"] >= 0) & ~t["alt"]
    assert (a + b)[use, j[use]].min() == 1
    return d, h, n, z, g, t, r, state, y, j, use


def symmetric(z, h, g):
    r = z["r"]
    x = h[r, -1]
    loc = x[:, :, :3]
    dist = np.linalg.norm(loc[:, :, None] - loc[:, None, :], axis=3)
    near = np.exp(-dist / 750)
    v = loc - h[r, -2, :, :3]
    v /= np.maximum(125, np.linalg.norm(v, axis=2, keepdims=True))
    live = g["live"]
    st = z["state"]
    cue = z["cue"]
    side = z["side"]
    forward = z["forward"]

    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    ready = live & (hand[..., 0] >= 4) & (hand[..., 1] > 0) & (hand[..., 2] == 0)
    peer = g["peer"]
    gear = g["gear"].clip(max=1.4)
    hp = g["health"]
    co = near * live[:, None, :]

    def one(row, i, j):
        # i and j constitute one potential directed pair.
        ally = i[:, None] // 5 * 5 + (i[:, None] + np.arange(1, 5)) % 5
        other = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
        c = row[:, None]
        target = j[:, None]
        source = i[:, None]
        helper = 5 * ally + target % 5
        competitor = 5 * source + other % 5
        active = live[c, ally]

        def bank(*cols):
            return np.column_stack(cols).astype("f")

        def quality(id):
            return (hp[c, id] + gear[c, id]) / 2

        def peak(v):
            return v.max(1)

        def total(v):
            return v.sum(1)

        def focus(link, shift=forward):
            q = st[c, link, 0]
            align = st[c, link, 2]
            visible = st[c, link, 9]
            fraction = (visible + side[c, link, 0] + side[c, link, 1] + shift[c, link, 0]) / 4
            return (0.25 + 0.75 * q) * (0.1 + 0.9 * align) * (0.2 + 0.8 * fraction) * (0.2 + 0.8 * st[c, link, 16])

        def count(link):
            return total(st[c, link, 16] * st[c, link, 9])

        def relative(slot, dst):
            delta = loc[c, dst] - loc[c, slot]
            return delta / np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)

        out = {}
        support = focus(helper) * active
        close = co[c, source, ally]
        cross = (1 - (relative(target, source) * relative(target, ally)).sum(2)).clip(0, 2) / 2
        out["roster"] = bank(
            active.sum(1),
            total(gear[c, ally] * active),
            total(hp[c, ally]),
            total(ready[c, ally]),
            total((gear[c, ally] > 0.65) * active),
            total(hp[c, ally] * ready[c, ally]),
        )
        out["near"] = bank(
            peak(close),
            total(close),
            total(close * ready[c, ally]),
            total(close * quality(ally)),
            peak(close * ready[c, ally]),
            total(active * cue[c, helper, 0]),
        )
        out["loaded"] = bank(
            count(helper),
            total(support),
            peak(support),
            total(support * cross),
            total(support) - peak(support),
            total(support * cue[c, helper, 0]),
            peak(support * quality(ally)),
        )

        def motion(owner):
            movement = v[c, owner]
            convergence = (movement * relative(ally, target)).sum(2)
            withdraw = (movement * relative(ally, source)).sum(2)
            return bank(
                total(close * convergence),
                total(support * convergence),
                total(close * withdraw),
                peak(close * convergence),
                total(near[c, ally, target] * active * convergence),
                total(support * np.linalg.norm(movement, axis=2)),
            )

        out["motion"] = motion(ally)
        out["rotated"] = motion(peer[c, ally])

        def objective(site):
            distance = g["route"][:, site]
            dedicated = np.exp(-distance / 1200) * live
            local = dedicated[c, ally]
            advance = g["step"][c, site, -1, ally]
            return bank(
                dedicated[row, i],
                g["step"][row, site, -1, i],
                total(local),
                total(advance * local),
                total(close * advance),
                total(support * local),
                g["align"][row, site, i, 0],
                g["carrier"][row, i],
            )

        out["site"] = objective(0)
        out["opposite"] = objective(1)
        # Edges between the focal player and the four non-paired rivals.
        inward = 5 * other + source % 5

        def weight(link, axis=2):
            proj = forward[c, link, 0]
            close = side[c, link, :2].any(2)
            see = st[c, link, 9]
            aim = st[c, link, axis]
            loaded = st[c, link, 16]
            gap = st[c, link, 0]
            return bank(
                total(aim),
                peak(aim),
                total(loaded * aim),
                total(gap * aim),
                total(see * loaded),
                total(see * aim),
                total(proj * loaded * aim),
                total(close * loaded * aim),
            )

        out["inbound"] = weight(inward)
        out["rival"] = weight(competitor)
        # Shift the subject of other-directed lines, preserving the rival set.
        donor = peer[row, i][:, None]
        out["wrong"] = bank(weight(5 * other + donor % 5), weight(5 * donor + other % 5))
        out["prior"] = bank(weight(inward, 7), weight(competitor, 7))

        def speed_context(link):
            gap = st[c, link, 0]
            visible = st[c, link, 9]
            usable = st[c, link, 16]
            proj = forward[c, link, 0]
            edge = side[c, link, :2].any(2)
            return bank(
                total(gap),
                peak(gap),
                total(usable * gap),
                total(visible),
                total(edge),
                total(proj),
                total(proj * usable),
                total(edge * usable),
                total(cue[c, link, 0] * gap),
            )

        out["density"] = bank(speed_context(inward), speed_context(competitor))
        return out

    return one


def extra(one, row, id):
    i, j = I[id], J[id]
    p = one(row, i, j)
    q = one(row, j, i)
    return {k: v - q[k] for k, v in p.items()}


def predict(d, r, y, forms, groups):
    p = {k: np.full(len(r), np.nan) for k in forms}
    for tr, te in groups:
        for key, x in forms.items():
            model = fitlog(x[tr].astype(float), y[tr], 0.15)
            p[key][te] = model.predict_proba(x[te].astype(float))[:, 1]
    return p


def cached(one, z):
    r = z["r"]
    x = np.zeros((len(r), 25, 24), dtype="f")
    pos, j = np.where(z["valid"][:, :25])
    for a in range(0, len(pos), 32768):
        row = pos[a : a + 32768]
        col = j[a : a + 32768]
        block = extra(one, row, col)
        x[row, col] = np.column_stack([block[k] for k in ("inbound", "rival", "site")])
    assert np.isfinite(x).all()
    file = OUT / "reticleteam-local.npz"
    if file.exists():
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["x"], x)
    else:
        np.savez(file, r=r, x=x)
    return x


def pressure_rows(z, q, j):
    # Current off-pair weapons and event proxies only. A geometric heading
    # can point toward an enemy through a wall without actual awareness.
    pair = I[j[q]], J[j[q]]
    row = q[:, None]

    def risk(focal, paired):
        other = 5 * (paired[:, None] // 5) + (paired[:, None] + np.arange(1, 5)) % 5
        link = 5 * other + focal[:, None] % 5
        state = z["state"][row, link]
        v = z["cue"][row, link]
        pre = z["side"][row, link, :2].any(2) | (z["forward"][row, link, 0] > 0)
        aware = (state[:, :, 9] > 0) | (v[:, :, 4] > 0) | (v[:, :, 8] > 0) | (v[:, :, 1] > 0)
        ready = state[:, :, 16] > 0
        return dict(loaded=ready, aim=state[:, :, 2], old=state[:, :, 7], pre=pre, signal=aware, see=state[:, :, 9] > 0)

    return risk(*pair), risk(*pair[::-1])


def contrasts(d, r, z, q, j, y, p):
    a, b = pressure_rows(z, q, j)
    hidden = ~z["state"][q, j[q], 9:11].any(1)
    for cutoff in [15, 30]:
        threshold = np.exp(-cutoff / 20)

        def counts(x, threshold=threshold):
            load = x["loaded"] & (x["aim"] >= threshold)
            earlier = x["loaded"] & (x["old"] >= threshold)
            return {
                label: flag.sum(1)
                for label, flag in dict(
                    loaded=load,
                    near_ray=load & x["pre"],
                    unseen_ray=load & x["pre"] & ~x["see"],
                    unsignaled=load & ~x["signal"],
                    turned=load & ~earlier,
                    prior=earlier,
                ).items()
            }

        ca, cb = counts(a), counts(b)
        for label in ca:
            low = np.minimum(ca[label], cb[label])
            high = np.maximum(ca[label], cb[label])
            for number in (1, 2):
                # Compare one or at least two extra threats against none.
                keep = hidden & (low == 0) & ((high == 1) if number == 1 else (high >= 2))
                if keep.sum() < 20:
                    continue
                t = ca[label][keep] > cb[label][keep]
                hit = np.where(t, ~y[keep], y[keep])
                frame = d.iloc[r[q[keep]]]
                w = np.full(len(frame), 1 / len(frame))
                for name in ("full", "situation"):
                    expected = np.where(t, 1 - p[name][keep], p[name][keep])
                    gain = hit - expected
                    yield dict(
                        split="strict",
                        scope=label,
                        task="exposed_dies",
                        model=name,
                        ref="observed_minus_expected",
                        n=len(frame),
                        cone=cutoff,
                        multiple=number,
                        observed=hit.mean(),
                        events=hit.sum(),
                        predicted=expected.mean(),
                        gain=gain.mean(),
                        **compare(frame, gain, w),
                    )


def call(d, r, t, mass, old, new):
    # At most one call per round. Pair call is fixed before scoring direction.
    meta = d.iloc[r]
    group = meta.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    first = meta.seconds.to_numpy()
    winner = mass.argmax(1)
    for threshold in (0.10, 0.20, 0.30):
        eligible = np.flatnonzero(mass.max(1) >= threshold)
        idx = eligible[np.lexsort((first[eligible], group[eligible]))]
        idx = idx[np.unique(group[idx], return_index=True)[1]]
        p = winner[idx]
        a, b = sides(t["edge"][idx])
        pair = (a + b)[np.arange(len(idx)), p]

        def score(prob, idx=idx, p=p, a=a, b=b):
            left, right = sides(prob[idx, :50])
            c = np.arange(len(idx))
            guess = left[c, p] >= right[c, p]
            credit = np.where(guess, a[c, p], b[c, p])
            return guess, credit

        base, original = score(old)
        revised, value = score(new)
        frame = meta.iloc[idx]
        gain = value - original
        yield dict(
            split="strict",
            scope="first",
            task="call",
            model="situation",
            ref="full",
            n=len(idx),
            threshold=threshold,
            pair_credit=pair.sum(),
            changed=(revised != base).sum(),
            picks=value.sum(),
            prior=original.sum(),
            late_credit=(value * (t["lead"][idx] >= 64)).sum(),
            gain=gain.mean(),
            **compare(frame, gain, np.full(len(idx), 1 / len(idx))),
        )


def diagnostics(t, r, g, z, j, q):
    """Only outcomes and requested subgroups. Keep third-party contacts
    strictly earlier than the forecast kill rather than counting a
    same-tick contribution with unknown order.
    """
    a, b = I[j[q]], J[j[q]]
    lead = t["lead"][q]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r[q], :, :, 0]
    before = (gun > 0) & (gun < lead[:, None, None])
    row = np.arange(len(q))
    before[row, a, b] = False
    before[row, b, a] = False
    others = before[row, a].any(1) | before[row, b].any(1) | before[row, :, a].any(1) | before[row, :, b].any(1)
    i, j0 = I[t["k"][q]], J[t["k"][q]]
    hitting = before[row, i].any(1) | before[row, :, i].any(1)
    victim = before[row, j0].any(1) | before[row, :, j0].any(1)
    assert np.array_equal(hitting | victim, others)
    valid = g["live"][q]
    current = z["state"][q, j[q], 9:11].any(1)
    return dict(
        five=valid.all(1),
        depleted=~valid.all(1),
        no_sight=~current,
        sight=current,
        early=lead <= 64,
        late=lead > 64,
        no_other=~others,
        other=others,
        other_shooter=hitting & ~victim,
        other_victim=victim & ~hitting,
        both=hitting & victim,
    )


def summarize(d, r, y, p, scopes, split):
    losses = {name: (prob - y) ** 2 for name, prob in p.items()}
    pairs = [(k, "full") for k in p if k != "full"]
    if split == "strict":
        pairs += [("situation", k) for k in ("wrong", "prior", "pressure", "alternate", "site", "density")]
        pairs += [("motion", "rotated"), ("plus_motion", "situation")]
    for scope, subset in scopes.items():
        frame = d.iloc[r[subset]]
        w = np.full(len(frame), 1 / len(frame))
        for name, ref in pairs:
            if scope != "all" and (name, ref) not in [
                ("situation", "full"),
                ("pressure", "full"),
                ("situation", "wrong"),
            ]:
                continue
            current = losses[name][subset]
            base = losses[ref][subset]
            gain = base - current
            assert np.isfinite(gain).all()
            yield dict(
                split=split,
                scope=scope,
                task="direction",
                model=name,
                ref=ref,
                n=len(frame),
                base=base.mean(),
                brier=current.mean(),
                gain=gain.mean(),
                contribution=gain.sum() / len(y),
                picks=((p[name][subset] >= 0.5) == y[subset]).sum(),
                prior=((p[ref][subset] >= 0.5) == y[subset]).sum(),
                **compare(frame, gain, w),
            )


def joint(d, n, r, state, x, y, j, use, t):
    # Freeze the distribution over first pairs. Refit conditional direction
    # on known labels and score all possible pairs in each held fold.
    with np.load(OUT / "volleyfirst-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        old = f["full"]
    left, right = sides(old[:, :50])
    pair = left + right
    inputs = np.concatenate([state, x], axis=2)
    coef = np.full_like(pair, np.nan)
    for tr, te in folds(d, r, n, "strict")[1]:
        train = tr & use
        model = fitlog(inputs[train, j[train]].astype(float), y[train], 0.15)
        coef[te] = expit(inputs[te] @ model.coef_[0] + model.intercept_[0])
    order = np.arange(25).reshape(5, 5).T.ravel()
    new = np.c_[pair * coef, (pair * (1 - coef))[:, order], old[:, 50]]
    np.testing.assert_allclose(new.sum(1), 1)
    truth = np.c_[t["edge"], t["k"] < 0]
    yield from call(d, r, t, pair, old, new)
    for label in ("edge", "victim", "shooter", "side"):
        target = reduce(truth, label)
        base = ((reduce(old, label) - target) ** 2).sum(1)
        current = ((reduce(new, label) - target) ** 2).sum(1)
        for scope, m in dict(all=r >= 0, core=r < n, extra=r >= n).items():
            frame = d.iloc[r[m]]
            gain = base[m] - current[m]
            yield dict(
                split="strict",
                scope=scope,
                task=label,
                model="situation",
                ref="full",
                n=len(frame),
                base=base[m].mean(),
                brier=current[m].mean(),
                gain=gain.mean(),
                **compare(frame, gain, np.full(len(frame), 1 / len(frame))),
            )


def main():
    d, h, n, z, g, t, r, state, y, j, use = load()
    one = symmetric(z, h, g)
    x = cached(one, z)
    q = np.flatnonzero(use)
    context = extra(one, q, j[q])
    b = state[use, j[use]]
    pressure = np.c_[context["inbound"], context["rival"]]
    np.testing.assert_array_equal(x[use, j[use]], np.c_[pressure, context["site"]])
    forms = dict(
        full=b,
        pressure=np.c_[b, pressure],
        situation=np.c_[b, x[use, j[use]]],
        wrong=np.c_[b, context["wrong"], context["site"]],
        prior=np.c_[b, context["prior"], context["site"]],
        alternate=np.c_[b, pressure, context["opposite"]],
        plus_motion=np.c_[b, x[use, j[use]], context["motion"]],
    )
    for k in ["inbound", "rival", "site", "roster", "near", "loaded", "density", "motion", "rotated"]:
        forms[k] = np.c_[b, context[k]]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        flag, groups = folds(d, r[use], n, split)
        keep = forms if split == "strict" else {k: forms[k] for k in ("full", "pressure", "situation", "wrong")}
        p = predict(d, r[use], y[use], keep, groups)
        scopes = dict(all=flag)
        if split == "strict":
            scopes.update(core=r[q] < n, extra=r[q] >= n, **diagnostics(t, r, g, z, j, q))
        rows.extend(summarize(d, r[use], y[use], p, scopes, split))
        if split == "strict":
            rows.extend(contrasts(d, r, z, q, j, y[use], p))
        print(split, flush=True)
    rows.extend(joint(d, n, r, state, x, y, j, use, t))
    table = pd.DataFrame(rows)
    table.round(10).to_csv(OUT / "reticleteam.csv", index=False)
    print(
        table.query("model=='situation' and scope=='all'")[
            ["split", "task", "ref", "brier", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
