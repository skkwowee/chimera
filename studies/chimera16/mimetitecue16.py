"""Mimetite. How does an opening change the risk to each player?

Development-only spectator study at Adamite's clocks. A living shooter
has a teammate and makes their first eligible miss 1..16 ticks after an
opposing kill. Follow the rival with highest predicted pressure on a
projected open line. Preserve all clocks, including no exchange and short
rounds. Forecast each player's death by 64 ticks or round end and
shooter-side round win. Death includes any cause. These two deaths do
not necessarily represent a trade. No causal or perception claims.

Fix Adamite Full's held-out exchange chance, counterpart and direction.
The 21 branches are the rival giving or receiving first gun damage with
each member of the shooter's side, plus no exchange. Only training sees
which branch occurred, using average features for ties. Fit logits for
the outcomes with an observed branch descriptor. At test, evaluate all
possibilities and average by forecast mass. Oracle uses the future
branch distribution at test as a hindsight diagnostic only.

Base reproduces Adamite's resource and branch prices. Light appends its
exchange gate inputs scaled to .35 after training-only standardization,
excluding the original resource block and repeated rival HP and gear
value. Keep the common ridge penalty of 80. Quarter, Half and Unit vary
that scale. These weights were explored in a development pilot. Direct
omits branch terms with the same Light inputs. Raw fits the larger pooled
Adamite inputs. Pair uses only the added shooter/rival activity, aim and
projected lines. Support uses the pooled side and teammate summaries.
Kit uses the rival's family, report cadence, ammo and timer proxies.
Static drops added projected lines and pressure. All keep the common
forecast. Role retains direction but omits member features. Unsigned
keeps member features without direction. Wrong cycles those features
among living members, retaining role and direction. Refit controls.
Fixed applies the original Light prices to the wrong member at test.

Swap cycles the member readings in the extra direct shooter and pooled
terms, preserving role and projection of the original shooter. Delayed
ends the new gun report and damage ages and rival cadence 32 ticks
earlier and uses earlier ammo readings rolled forward by Adamite.
Other replaces only the rival's added activity, weapon family, cadence,
ammo and timer features with a different living rival where possible.
These controls leave the first-exchange forecast unchanged.

For joint survival fit rival death conditional on shooter death in
training and integrate both shooter states inside each branch. Sum
squared errors over neither death, shooter only, rival only and both.
Independent multiplies marginal estimates inside each branch. Flat
multiplies after averaging. Reverse conditions shooter death on rival
death. Strong doubles the scale of the conditioning death flag to test
weaker shrinkage of that interaction. Direct_chain omits exchange
terms but models dependence between the two deaths. Relay fits round win given both deaths in
training and integrates all four forecast states, using the same Light
context. Resource_relay uses just resource inputs for that final step.

Strict excludes teams, event and map. Teams permits the same map. Maps
excludes only map. First selects earliest eligible miss per round. Peer
requires another living rival. Late requires the selected rival's first
projected opening beyond 16 ticks. Positive Brier gains favor the second
design. Intervals resample whole series 10,000 times at fixed forecasts
without multiplicity correction. Calibration and alerts give forecast
and observed rates. Use the largest probability at the first threshold
crossing tick per round. Median lead in seconds at 64 Hz on hits. Examples
chosen after scoring.
"""

import adamitecue16 as ad
import numpy as np
import pandas as pd
from adamitecue16 import cat, choice, development, e, er, g, l, m, p, r


def context(b, arms, w, base):
    z = arms["full"][0]
    k = b["core"].shape[1] - 2
    np.testing.assert_array_equal(b["core"], np.c_[z[:, :k], z[:, k + 3 : k + 5]])
    trim = np.c_[z[:, k : k + 3], z[:, k + 5 :]]
    ids = np.arange(len(w))
    actor = b["actor"]
    rival = b["priority"]
    assert trim.shape == (len(ids), 96)
    np.testing.assert_allclose(trim[:, 3:18], w[ids, actor, :15])
    np.testing.assert_allclose(trim[:, 67:73], b["rival_kit"])

    def pool(row, mask):
        return (row * mask[:, :, None]).max(1)

    def pooled(row):
        return np.c_[pool(row, b["valid"]), pool(row, b["ally"])]

    np.testing.assert_allclose(trim[:, 29:67], pooled(w))
    who = l.rotate(b["valid"])
    peer = w[ids[:, None], who].copy()
    peer[:, :, 0] = w[:, :, 0]
    swapped = trim.copy()
    swapped[:, 3:18] = peer[ids, actor, :15]
    swapped[:, 29:67] = pooled(peer)
    events = r.f.k.events()
    at = (100 * b["r"][:, None] + np.arange(10)[None, :]) * 10**7 + b["t"][:, None]

    def recent(delay):
        q = at - delay
        fields = []
        for key in ("shot", "give", "take"):
            arr = events[key]
            j = np.searchsorted(arr, q, side="right") - 1
            age = np.where(j >= 0, q - arr[j.clip(0)], 999).clip(0, 999)
            fields.append(np.exp(-age / 12))
        return np.stack(fields, axis=2)

    current = recent(0)
    np.testing.assert_allclose(current[ids, rival], trim[:, :3])
    older = recent(32)
    stale = w.copy()
    stale[:, :, 6:9] = older
    delayed = trim.copy()
    delayed[:, :3] = older[ids, rival]
    delayed[:, 9:12] = older[ids, actor]
    delayed[:, 29:67] = pooled(stale)
    kit = arms["full"][1][ids, actor, -44:-24]
    # Retrieve family codes for all slots, not just the opposing rival.
    family = er.weapons(b, 0)[0]
    pulse, windows, *_ = er.cadence(b, events["shot"], 0)
    gear = er.gear(family, pulse, windows)
    np.testing.assert_array_equal(kit, gear[ids, rival])
    np.testing.assert_array_equal(gear[ids, rival], trim[:, 67:87])
    pulse, windows, *_ = er.cadence(b, events["shot"], 32)
    delayed[:, 67:87] = er.gear(family, pulse, windows)[ids, rival]
    delayed[:, 87:] = arms["older"][0][:, -9:]
    enemy = r.poses(base)[2][b["ix"]]
    alt = l.rotate(enemy)[ids, rival]
    np.testing.assert_array_equal(alt != rival, b["other_available"])
    other = trim.copy()
    other[:, :3] = current[ids, alt]
    other[:, 67:87] = gear[ids, alt]
    other[:, 87:] = arms["wrong"][0][:, -9:]
    own = (actor[:, None] == np.arange(10)[None, :])[:, :, None].astype(float)
    role = cat(own, b["ally"][:, :, None]) * 4
    sign = cat(own, np.ones_like(own)) * 4

    def terms(features, mode="full"):
        front = role if mode == "role" else cat(role, features * 2)
        if mode == "unsigned":
            return np.concatenate([front, front], 1)
        return np.concatenate([cat(front, sign), cat(front, -sign)], 1)

    source = b["candidate"]
    branch = dict(
        full=terms(source),
        wrong=terms(source[ids[:, None], who]),
        role=terms(source, "role"),
        unsigned=terms(source, "unsigned"),
    )
    keep = np.r_[0:18, 29:44, 48:63, 67:96]
    extra = dict(
        light=trim,
        swap=swapped,
        delayed=delayed,
        other=other,
        pair=trim[:, :29],
        support=trim[:, 29:67],
        kit=trim[:, 67:],
        static=trim[:, keep],
    )
    return extra, branch


def exchange(b, w, z, feature, tr, te):
    live = b["valid"]
    hit = b["hit"]
    y = b["truth"]
    data = tr & hit
    model = choice(w[data], y[data], live[data], 10)
    assign = model(w[te], live[te])
    xx, st = m.transform(z, tr)
    gate = m.expit(st(z[te]) @ m.logistic(xx, hit[tr], penalty=120))
    q, slot = np.where((y > 0) & tr[:, None])
    raw = feature[q, slot]
    xx, st = m.transform(raw, np.arange(len(q)))
    c = m.logistic(xx, b["direction"][q, slot], penalty=120)
    test = feature[te].reshape(-1, feature.shape[2])
    h = m.expit(st(test) @ c).reshape(-1, 10)
    u = gate[:, None] * assign
    probs = np.c_[u * h, u * (1 - h), 1 - gate]
    np.testing.assert_allclose(probs.sum(1), 1)
    return probs


def survival(s, r0, r1):
    return np.stack(((1 - s) * (1 - r0), s * (1 - r1), (1 - s) * r0, s * r1), -1)


def logits(x, y, penalty=80):
    return np.column_stack([m.logistic(x, t, penalty=penalty) for t in y.T])


def fit(b, w, arms, pool, extra, branch, cv, wide):
    y = b["outcome"]
    truth = b["joint"]
    n = len(y)
    scores = {}
    states = {}
    forecasts = np.zeros_like(truth)

    def write(bank, key, te, val):
        bank.setdefault(key, np.full((n, val.shape[1]), np.nan))[te] = val

    for tr, te in zip(*cv, strict=True):
        if not te.any():
            continue
        prob = exchange(b, w, *arms["full"], tr, te)
        forecasts[te] = prob
        base, st = m.transform(b["core"], tr)
        base_test = st(b["core"][te])
        specs = dict(base=(base, base_test))
        for key, raw in extra.items():
            if not wide and key in ("pair", "support", "kit"):
                continue
            xx, st = m.transform(raw, tr)
            test = st(raw[te])
            weights = {key: 0.35}
            if key == "light":
                weights.update(half=0.5, unit=1.0)
                if wide:
                    weights["quarter"] = 0.25
            for label, scale in weights.items():
                specs[label] = (np.c_[base, xx[:, 1:] * scale], np.c_[base_test, test[:, 1:] * scale])
        for key in ("wrong", "role", "unsigned"):
            specs[key] = specs["light"]

        def save(key, v, te=te):
            write(scores, key, te, v)

        def state(key, v, te=te):
            write(states, key, te, v)

        def average(x, prob=prob):
            return (prob[:, :, None] * x).sum(1)

        for name, (train, test) in specs.items():
            terms = branch.get(name, branch["full"])
            observed = (terms[tr] * truth[tr, :-1, None]).sum(1)
            expanded = np.c_[train, observed]
            beta = logits(expanded, y[tr])
            zero = test @ beta[: train.shape[1]]

            def price(term, zero=zero, te=te, beta=beta, train=train):
                contact = zero[:, None, :] + term[te] @ beta[train.shape[1] :]
                return m.expit(np.concatenate((contact, zero[:, None, :]), 1))

            prices = price(terms)
            estimate = average(prices)
            save(name, estimate)
            if name == "light":
                save("fixed", average(price(branch["wrong"])))
                save("oracle", (truth[te, :, None] * prices).sum(1))
            if name in ("base", "light", "half", "unit"):
                direct = "direct" if name == "light" else name + "_direct"
                marginal = m.expit(test @ logits(train, y[tr]))
                save(direct, marginal)
            if not wide and name not in ("base", "light", "half", "unit", "unsigned", "static"):
                continue
            # Forecast rival loss under each possible shooter outcome.
            tag = y[tr, 0] * 4
            c = m.logistic(np.c_[expanded, tag], y[tr, 1], penalty=80)
            r0 = test @ c[: train.shape[1]]
            cond = np.c_[r0[:, None] + terms[te] @ c[train.shape[1] : -1], r0]
            s = prices[:, :, 0]
            both = average(survival(s, m.expit(cond), m.expit(cond + 4 * c[-1])))
            state(name, both)
            if name in ("base", "light"):
                state(direct, survival(marginal[:, 0], marginal[:, 1], marginal[:, 1]))
            if name == "light":
                for label, first, second, scale in (("reverse", 1, 0, 4), ("strong", 0, 1, 8)):
                    cc = m.logistic(np.c_[expanded, y[tr, first] * scale], y[tr, second], penalty=80)
                    initial = test @ cc[: train.shape[1]]
                    odds = np.c_[initial[:, None] + terms[te] @ cc[train.shape[1] : -1], initial]
                    result = average(survival(prices[:, :, first], m.expit(odds), m.expit(odds + scale * cc[-1])))
                    state(label, result[:, [0, 2, 1, 3]] if first else result)
                state("independent", average(survival(s, prices[:, :, 1], prices[:, :, 1])))
                state("flat", survival(estimate[:, 0], estimate[:, 1], estimate[:, 1]))
                coef = m.logistic(np.c_[train, tag], y[tr, 1], penalty=80)
                a = test @ coef[:-1]
                state("direct_chain", survival(marginal[:, 0], m.expit(a), m.expit(a + 4 * coef[-1])))
                np.testing.assert_allclose(both[:, 1] + both[:, 3], estimate[:, 0])
                for key, u, v in (("relay", train, test), ("resource_relay", base, base_test)):
                    coeff = m.logistic(np.c_[u, 4 * y[tr, :2]], y[tr, 2], penalty=80)
                    shifts = 4 * np.array([0.0, coeff[-2], coeff[-1], coeff[-2:].sum()])
                    win = m.expit((v @ coeff[:-2])[:, None] + shifts)
                    save(key, np.c_[estimate[:, 0], both[:, 2] + both[:, 3], (both * win).sum(1)])
        if wide:
            u, st = m.transform(pool, tr)
            save("raw", m.expit(st(pool[te]) @ logits(u, y[tr], 120)))
    for val in [*scores.values(), *states.values()]:
        assert np.all((val >= 0) & (val <= 1))
    for val in states.values():
        np.testing.assert_allclose(val.sum(1), 1)
    np.testing.assert_allclose(forecasts.sum(1), 1)
    return scores, states, forecasts


def example(b, idx, label, preds, forecasts):
    j = idx
    row = b["frame"].iloc[j]
    actor = b["actor"][j]
    rival = b["priority"][j]
    first = np.flatnonzero(b["joint"][j, :20])
    print(
        "replay",
        label,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "shooter",
        g.slot(actor),
        "rival",
        g.slot(rival),
        str(b["names"][j, rival]),
        "forecast take give none",
        np.round([forecasts[j, :10].sum(), forecasts[j, 10:20].sum(), forecasts[j, -1]], 3),
        "actual",
        [("take" if q < 10 else "give", g.slot(q % 10)) for q in first],
        "delay",
        b["lag"][j],
        "death ticks",
        b["times"][j],
        "outcome",
        b["outcome"][j],
        "base direct light",
        *[np.round(preds[name][j], 4) for name in ("base", "direct", "light")],
        flush=True,
    )


def alarms(rows, b, preds, forecasts):
    for name in ("base", "direct", "light", "unit"):
        for k, (tag, cuts) in enumerate((("shooter_death", (0.35, 0.55)), ("rival_death", (0.25, 0.45)))):
            v = preds[name][:, k]
            for cut in cuts:
                idx = e.first_crossing(b, v, cut)
                if not len(idx):
                    continue
                hit = b["outcome"][idx, k] > 0
                lead = b["times"][idx[hit], k]
                rows.append(
                    dict(
                        panel="alarm",
                        split="strict",
                        scope="round",
                        design=name,
                        endpoint=tag,
                        n=len(idx),
                        threshold=cut,
                        one=v[idx].mean(),
                        two=hit.mean(),
                        hits=hit.sum(),
                        rounds=len(np.unique(b["r"])),
                        median_s=np.median(lead) / 64 if len(lead) else np.nan,
                    )
                )
                if name == "light" and cut == cuts[1]:
                    for label, mask in (("hit", hit), ("miss", ~hit)):
                        q = idx[mask]
                        if not len(q):
                            continue
                        j = q[np.argmax(v[q] - preds["base"][q, k])]
                        example(b, j, tag + " " + label, preds, forecasts)


def report(rows, b, split, preds, states, forecasts):
    y = b["outcome"]
    keys = ["shooter_death", "rival_death", "win"]
    ids = np.arange(len(y))
    truth = np.eye(4)[(y[:, 0] + 2 * y[:, 1]).astype(int)]
    labels = ["neither", "shooter_only", "rival_only", "both"]
    loss = {key: (v - y) ** 2 for key, v in preds.items()}
    combined = {}
    for key, v in states.items():
        w = (v - truth) ** 2
        combined[key] = np.c_[w.sum(1), w]
    if split == "strict":
        for name in ("base", "direct", "light", "relay", "half", "unit"):
            g.summarize(rows, b["frame"], "calibration", split, "all", name, keys, preds[name], y)
            for col, tag in enumerate(keys):
                prob = preds[name][:, col]
                for lower, upper in ((0, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 1.00001)):
                    idx = (prob >= lower) & (prob < upper)
                    if not idx.any():
                        continue
                    rows.append(
                        dict(
                            panel="bin",
                            split=split,
                            scope="all",
                            design=name,
                            endpoint=tag,
                            n=idx.sum(),
                            one=prob[idx].mean(),
                            two=y[idx, col].mean(),
                            threshold=lower,
                        )
                    )
        for name, v in states.items():
            g.summarize(rows, b["frame"], "survival_calibration", split, "all", name, labels, v, truth)
        alarms(rows, b, preds, forecasts)
        # Check that baseline held-out forecasts reproduce the Adamite study.
        print("brier", loss["base"].mean(0), loss["direct"].mean(0), loss["light"].mean(0))
    scopes = dict(all=ids, first=e.first(b, ids))
    if split == "strict":
        scopes.update(
            peer=np.flatnonzero(b["other_available"]),
            late=np.flatnonzero(b["delay"] > 16),
            early=np.flatnonzero(b["delay"] <= 16),
            firearm=np.flatnonzero(b["firearm"]),
            restricted=np.flatnonzero(b["restricted"]),
        )
    for scope, idx in scopes.items():
        arms = [
            (key, "light")
            for key in ("base", "direct", "swap", "delayed", "other", "wrong", "role", "unsigned", "half", "unit")
        ]
        if scope in ("all", "first"):
            arms += [
                (key, "light") for key in ("pair", "support", "kit", "static", "fixed", "raw", "quarter", "oracle")
            ]
            arms += [
                ("base", "half"),
                ("base", "unit"),
                ("base_direct", "base"),
                ("base_direct", "light"),
                ("half_direct", "half"),
                ("unit_direct", "unit"),
            ]
        p.score(rows, b, split, scope, idx, arms, loss, keys, "outcome")
        joint = [(key, "light") for key in ("base", "direct", "direct_chain", "flat", "independent")]
        if scope in ("all", "first"):
            joint += [
                (key, "light")
                for key in (
                    "swap",
                    "delayed",
                    "other",
                    "wrong",
                    "role",
                    "unsigned",
                    "static",
                    "pair",
                    "support",
                    "kit",
                    "half",
                    "unit",
                    "reverse",
                    "strong",
                )
            ]
        p.score(rows, b, split, scope, idx, joint, combined, ["joint", *labels], "survival")
        arms = [
            ("light", "relay"),
            ("base", "relay"),
            ("direct", "relay"),
            ("resource_relay", "relay"),
            ("light", "resource_relay"),
        ]
        p.score(rows, b, split, scope, idx, arms, {k: v[:, 1:] for k, v in loss.items()}, keys[1:], "relay")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    split=split,
                    scope=scope,
                    design="observed",
                    endpoint="joint",
                    n=len(idx),
                    exchange=b["hit"][idx].sum(),
                    wins=y[idx, 2].sum(),
                    **dict(zip(labels, truth[idx].sum(0), strict=True)),
                )
            )


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, pool = ad.dataset(base)
    i = b["ix"]
    rival = (100 * b["r"] + b["priority"]) * 10**7 + b["t"]
    b["times"] = np.c_[base["events"][i, 3], p.forward(r.f.k.events(), rival, "dead")]
    np.testing.assert_array_equal(b["times"] <= 64, b["outcome"][:, :2] > 0)
    extra, branch = context(b, arms, w, base)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        pred = fit(b, w, arms, pool, extra, branch, (cv[0][:, i], cv[1][:, i]), split == "strict")
        report(rows, b, split, *pred)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "mimetitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
