"""Epidote. Infer the condition of each surviving opponent from public events.

Primary on the strict 13,905 Citrine no-screen friendly pauses at kill
+32 ticks. Compare Joint to Dolomite Inferred with the same opponent
buy distribution and own-side Ledger controls. A survivor is wounded
at <=50 HP, healthy and stocked at >50 HP with armor and equipment
value >=3200, otherwise healthy and light. Equipment value includes
utility and is not evidence of a specific gun. Fit the first split
unconditionally and the second among healthy players. For a check on
specific weapons, predict whether a survivor held an AWP as active
weapon at the original kill, half a second earlier.

Within each training partition fit conditional logistic prices on
Ledger, true enemy buy tier and counts of wounded and stocked enemies.
Integrate counts by a product of per-player probabilities separately
within each of three hypothetical buy tiers. Then integrate the buy
tier. Conditional independence within a buy tier is an approximation.
No held equipment or health label or held win prediction enters a fit.
Prior results within this demo are online public inputs only. Recreate
the private /tmp log with dolomitevalue16.py --feed redirected to
/tmp/ch16-dolomite-feed.log.

Use only shared friendly telemetry and public announcements. For each
opponent count publicly credited kills by class, recency, and friendly
fire before each death they caused. Also pool recent friendly discharges
by fallen and still-living teammates. Shot counts do not prove a duel,
damage, deliberate support or perception. No credit from the hurt log.
No unseen enemy positions, armor, HP, weapon or current inventory are
used at inference. Public slot references only associate killfeed events.
The predicted team is evaluated independently of the other perspective.

Controls include team evidence alone, pooling actor estimates, shuffling
which dead allies' fire attaches to each killer, using earlier fire,
and separately pricing only wound or only stocked counts. Blend averages Joint and Inferred. Credit uses
public killer attributes but no friendly shot counts. Swap shifts the
complete personal histories across all enemy slots including the dead,
leaving the set of eligible survivors unchanged. Earlier shifts every
friendly firing interval backward by its own duration. Active AWP is
a diagnostic label only. All refits overlap. Series intervals condition
on fixed forecasts and omit development selection. First uses earliest
eligible pause per side in a round. Individual scores use equal total
weight per pause.

Exploratory sensitivity. Shared keeps public kill attributes and
team discharges but drops the firing windows linked to a specific
killer. Old_fit refits on earlier rather than immediate volleys.
Fraction uses the share of opponents in each latent state in place
of counts. Neutral bypasses Joint on pistol rounds, where the largest
absolute shifts were observed. Original means the just-announced
enemy killer at +32. Other players were also alive then. For low-HP
alerts evaluate the highest probability surviving opponent at the
first pause reaching 30 percent in a round for that side. Right is
that individual at 50 HP or lower at the pause, not a later casualty.
"""

import numpy as np
import pandas as pd
from dolomitevalue16 import OUT, SPLITS, align, announced, development, evaluate, first, logistic, past, scale, target
from epidotebank16 import load
from scipy.special import expit


def roster(z, ev, level):
    n = len(z["r"])
    raw = np.load(OUT / "popfire-local.npz")["events"]
    shot = raw[(raw[:, 5] == 2) & (raw[:, 4] > 0) & (raw[:, 2] >= 0)]
    left, right = np.searchsorted(shot[:, 0], [z["r"], z["r"] + 1])
    start, stop = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    live = np.zeros((n, 5), bool)
    public = np.zeros((n, 5, 9), "f")
    own = np.zeros((2, n, 5, 4), "f")
    fire = np.zeros((2, n, 6), "f")
    for k, (_r, t, s) in enumerate(zip(z["r"], z["tick"], z["side"], strict=True)):
        u, v = start[k], stop[k]
        _, dt, a, b, _, _, _ = ev[u:v].T
        known = dt <= t
        alive = np.ones(10, bool)
        dead = known & (b >= 0)
        alive[b[dead]] = False
        live[k] = alive[5 * (1 - s) + np.arange(5)]
        _, ts, slot, *_ = shot[left[k] : right[k]].T
        friend = (slot // 5 == s) & (ts <= t)
        ts = ts[friend]
        slot = slot[friend]
        for h in (0, 1):
            for c, span in enumerate((32, 128, 384)):
                valid = (ts > t - span * (1 + h)) & (ts <= t - span * h)
                fire[h, k, 2 * c : 2 * c + 2] = np.log1p(np.bincount(alive[slot[valid]].astype(int), minlength=2))
        for q in np.flatnonzero(dead & (a >= 0) & (a // 5 != s) & (b // 5 == s)):
            slot0 = a[q] % 5
            stamp = dt[q]
            age = t - stamp
            cat = level[u + q]
            public[k, slot0, cat] += 1
            public[k, slot0, 5] += 1
            public[k, slot0, 6] += age == 32
            public[k, slot0, 7] += np.exp(-age / 160)
            public[k, slot0, 8] += age <= 128 and cat >= 3
            for h in (0, 1):
                for c, span in enumerate((32, 128)):
                    before = (ts > stamp - span * (1 + h)) & (ts <= stamp - span * h)
                    personal = before & (slot == b[q])
                    own[h, k, slot0, c] += np.log1p(personal.sum())
                    own[h, k, slot0, c + 2] += np.log1p((before & ~personal).sum())
    np.testing.assert_array_equal(live.sum(1), z["counts"][:, 1])
    row, j = np.where(live)
    return row, j, public, own, fire


def outcomes(z, r, j):
    # Hidden state for supervision or evaluation only.
    pool = []
    for h in range(4):
        with np.load(OUT / f"camelliacue-{h}-local.npz") as f, np.load(OUT / f"dahliagrid-{h}-local.npz") as b:
            np.testing.assert_array_equal(f["kills"], b["kills"])
            pool.append((f["kills"], b["x"][:, 7, :, 5:8], f["weapon"][:, 1] == "awp"))
    kills, x, scope = [np.concatenate(v) for v in zip(*pool, strict=True)]
    keys = pd.MultiIndex.from_arrays(kills[:, :2].T)
    unique = ~keys.duplicated(keep=False)
    ids = keys[unique].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"] - 32]))
    assert ids.min() >= 0
    match = np.flatnonzero(unique)[ids]
    slot = 5 * (1 - z["side"][r]) + j
    hp, armor, gear = x[match[r], slot].T
    assert (hp > 0).all()
    np.testing.assert_array_equal((x[match, :, 0] > 0).sum(1), z["counts"][:, :2].sum(1))
    wounded = hp <= 50
    strong = ~wounded & (armor > 0) & (gear >= 3200)
    awp = scope[match[r], slot]
    print("opponents, wounded, stocked, scope", len(r), wounded.sum(), strong.sum(), awp.sum(), flush=True)
    return np.c_[wounded, strong, awp].astype("f")


def features(d, z):
    ev, level = align()
    c = announced(z, ev, level)[:, 0]
    prior = past(d, z, ev, level)
    ledger = z["ledger"]
    np.testing.assert_array_equal(np.c_[prior, c].astype("f"), z["public"])
    r, j, identity, own, shot = roster(z, ev, level)
    # Compress the public team context before repeating for each opponent.
    basic = np.c_[ledger[:, [0, 1, 5, 6, 8, 17, 19, 20, 21]], c[:, :7], prior[:, :4]].astype("f")
    x = basic[r]
    facts = identity[r, j]
    other = (j + 1) % 5
    plus = np.c_[x, shot[0, r], facts, own[0, r, j]]
    return (
        r,
        j,
        facts[:, 6] > 0,
        dict(
            plain=x,
            credit=np.c_[x, facts],
            full=plus,
            shared=np.c_[x, facts, shot[0, r]],
            old_fit=np.c_[x, shot[1, r], facts, own[1, r, j]],
            earlier=np.c_[x, shot[1, r], facts, own[1, r, j]],
            swap=np.c_[x, shot[0, r], identity[r, other], own[0, r, other]],
            miscredit=np.c_[x, shot[0, r], facts, own[0, r, other]],
        ),
    )


def models(x, classes, y):
    features = np.c_[x, classes * 3]
    intact = y[:, 0] == 0
    labels = [logistic(features, y[:, 0]), logistic(features[intact], y[intact, 1]), logistic(features, y[:, 2])]
    params = np.stack(labels, 1)

    def apply(a):
        logits = (a @ params[:-3])[:, None, :] + params[None, -3:, :] * 3
        prob = expit(logits)
        prob[:, :, 1] *= 1 - prob[:, :, 0]
        return prob

    return apply


def integrate(probs, idx, counts):
    # Joint count distribution conditional on each hypothetical buy tier.
    q = np.zeros((len(counts), 3, 6, 6))
    q[:, :, 0, 0] = 1
    start = counts.cumsum() - counts
    np.testing.assert_array_equal(idx, np.repeat(np.arange(len(counts)), counts))
    for j in range(5):
        mask = counts > j
        p = probs[start[mask] + j, :, :2]
        v = q[mask]
        u = v * (1 - p.sum(2))[:, :, None, None]
        u[:, :, 1:] += v[:, :, :-1] * p[:, :, 0, None, None]
        u[:, :, :, 1:] += v[:, :, :, :-1] * p[:, :, 1, None, None]
        q[mask] = u
    np.testing.assert_allclose(q.sum((2, 3)), 1, atol=0.000002)
    return q


def prices(x, y, test, buy, actual, denom, remaining):
    modes = {}
    wounded, heavy = np.indices((6, 6))
    for name, use in dict(joint=[0, 1], inferred=[], wound=[0], stock=[1]).items():
        v = np.c_[x, buy * 4, actual[:, use] * 3].astype("f")
        w = logistic(v, y)
        n = x.shape[1]
        offset = (test @ w[:n])[:, None] + 4 * w[None, n : n + 3]
        grid = np.stack([wounded, heavy], 2)[:, :, use]
        effect = grid @ (w[n + 3 :] * 3)
        modes[name] = expit(offset[:, :, None, None] + effect)
    grid = np.stack([wounded, heavy], 2)
    v = np.c_[x, buy * 4, actual / denom[:, None] * 5].astype("f")
    w = logistic(v, y)
    offset = (test @ w[:n])[:, None] + 4 * w[None, n : n + 3]
    effect = (grid @ (w[n + 3 :] * 5))[None, :, :] / remaining[:, None, None]
    modes["fraction"] = expit(offset[:, :, None, None] + effect[:, None])
    return modes


def forecast(z, fold, r, features, y, buys):
    win = z["win"].astype("f")
    n = len(win)
    tier = z["buy_" + fold].astype(float)
    ref = (tier * z["value_" + fold]).sum(1)
    price = {
        k: np.zeros(n)
        for k in [
            "joint",
            "fraction",
            "stock",
            "wound",
            "inferred",
            "plain",
            "credit",
            "shared",
            "old_fit",
            "swap",
            "earlier",
            "miscredit",
            "pooled",
        ]
    }
    pred = {k: np.zeros_like(y) for k in [*features, "pooled"]}
    count = np.bincount(r)
    actual = np.stack([np.bincount(r, y[:, k]) for k in [0, 1]], 1).astype("f")
    for tr, te in zip(z["train_" + fold], z["test_" + fold], strict=True):
        assert not np.intersect1d(z["r"][tr], z["r"][te]).size
        x = scale(z["ledger"], tr)(z["ledger"])
        laws = prices(x[tr], win[tr], x[te], buys[tr], actual[tr], count[tr], count[te])
        u, v = tr[r], te[r]
        idx = (te.cumsum() - 1)[r[v]]
        estimates = {}
        for name in ("plain", "credit", "shared", "old_fit", "full"):
            transform = scale(features[name], u)
            fit = models(transform(features[name][u]), buys[r[u]], y[u])
            estimates[name] = fit(transform(features[name][v]))
        for name in ("swap", "miscredit", "earlier"):
            estimates[name] = fit(transform(features[name][v]))
        start = count[te].cumsum() - count[te]
        estimates["pooled"] = (np.add.reduceat(estimates["full"], start, axis=0) / count[te, None, None])[idx]
        for k, guess in estimates.items():
            pred[k][v] = (guess * tier[r[v], :, None]).sum(1)
            mass = integrate(guess, idx, count[te]) * tier[te, :, None, None]
            if k == "full":
                for key, table in laws.items():
                    price[key][te] = (mass * table).sum((1, 2, 3))
            else:
                price[k][te] = (mass * laws["joint"]).sum((1, 2, 3))
    np.testing.assert_allclose(price["inferred"], ref, atol=2e-5)
    price["inferred"] = ref
    price["blend"] = (price["inferred"] + price["joint"]) / 2
    return price, pred


def report(z, d, s, r, j, y, price, pred, rows, original):
    frame = d.iloc[z["r"]].reset_index(drop=True)
    f = first(z["r"] * 2 + z["side"], z["tick"], np.zeros(len(frame)), np.ones(len(frame), bool))
    test = [
        ("inferred", "joint"),
        ("inferred", "wound"),
        ("inferred", "stock"),
        ("inferred", "blend"),
        ("credit", "joint"),
        ("plain", "joint"),
    ]
    test.extend([(k, "joint") for k in ("pooled", "swap", "miscredit", "earlier", "wound", "stock")])
    pistol = np.isin(frame["round"], [1, 13])
    price["neutral"] = np.where(pistol, price["inferred"], price["joint"])
    test.extend(
        [
            ("inferred", "fraction"),
            ("joint", "fraction"),
            ("inferred", "neutral"),
            ("shared", "joint"),
            ("old_fit", "joint"),
        ]
    )
    masks = dict(all=np.arange(len(frame)), first=f)
    if s == "strict":
        masks["pistol"] = np.flatnonzero(pistol)
        masks["guns"] = np.flatnonzero(~pistol)
        masks["solo"] = np.flatnonzero(z["counts"][:, 1] == 1)
        masks["many"] = np.flatnonzero(z["counts"][:, 1] > 1)
        masks["later"] = np.setdiff1d(masks["all"], f)
    for scope, sel in masks.items():
        b = len(rows)
        evaluate(
            rows,
            s,
            "friendly",
            scope,
            frame.iloc[sel].reset_index(drop=True),
            z["win"][sel].astype(float),
            {k: v[sel] for k, v in price.items()},
            test if scope == "all" else test[:6],
            np.ones(len(sel)),
        )
        if scope == "all":
            for v in rows[b : b + 5]:
                print(
                    s,
                    scope,
                    v["ref"],
                    v["model"],
                    *[round(v[k], 8) for k in ["base", "score", "gain", "low", "high"]],
                    flush=True,
                )
    count = np.bincount(r)
    for k, tag in enumerate(["wounded", "stocked", "awp"]):
        values = {name: v[:, k].astype(float) for name, v in pred.items()}
        evaluate(
            rows,
            s,
            "friendly",
            "all",
            frame.iloc[r].reset_index(drop=True),
            y[:, k].astype(float),
            values,
            [(key, "full") for key in values if key != "full"],
            1 / count[r],
            task=tag,
        )
        if s == "strict":
            for name, sel in [("original", original), ("others", ~original)]:
                evaluate(
                    rows,
                    s,
                    "friendly",
                    name,
                    frame.iloc[r[sel]].reset_index(drop=True),
                    y[sel, k].astype(float),
                    {key: val[sel] for key, val in values.items()},
                    [(key, "full") for key in ("plain", "credit", "shared", "old_fit")],
                    np.ones(sel.sum()),
                    task=tag,
                )
    if s == "strict":
        from tidetail16 import intervals

        for model in ["full", "shared", "credit"]:
            p = pred[model][:, 0]
            ix = first(2 * z["r"][r] + z["side"][r], z["tick"][r], p, p >= 0.3)
            if len(ix) < 20:
                continue
            sub = frame.iloc[r[ix]].reset_index(drop=True)
            result = y[ix, 0].astype(float)
            ci = intervals(sub, np.ones(len(ix)) / len(ix), result[:, None])
            rows.append(
                dict(
                    split=s,
                    policy="friendly",
                    scope="first30",
                    task="wound_alert",
                    model=model,
                    n=len(ix),
                    series=sub.series.nunique(),
                    obs=result.mean(),
                    mean=p[ix].mean(),
                    hits=result.sum(),
                    low=ci["series_low"][0],
                    high=ci["series_high"][0],
                )
            )
            print("alert", model, len(ix), result.sum(), p[ix].mean(), flush=True)
        order = np.argsort(-abs(price["joint"] - price["inferred"]))
        for k in order[:3]:
            print(
                "case",
                z["r"][k],
                z["tick"][k],
                z["side"][k],
                frame["map"].iat[k],
                frame["round"].iat[k],
                price["inferred"][k],
                price["joint"][k],
                pred["full"][r == k].sum(0),
                z["win"][k],
                flush=True,
            )


def main():
    d = development()[0]
    z = load()
    r, j, original, x = features(d, z)
    y = outcomes(z, r, j)
    labels = target(z)
    rows = []
    for s in SPLITS:
        p, actor = forecast(z, s, r, x, y, labels)
        report(z, d, s, r, j, y, p, actor, rows, original)
    pd.DataFrame(rows).to_csv(OUT / "epidotevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
