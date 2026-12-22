"""Anatase. Transfer the value of getting equipped teammates to the bomb.

Fixed primary: Route vs Tanzanite Field, strict development win Brier
at the first eligible wounded survivor per round. First breaks tick ties
by original row order. Fit regular-clock win priors using only demos
available in that wound fold. Use the prior as a logit offset for a
new fit of exactly the Field injury features on the training wounds.
No held outcomes or held projections are ever used for fitting. Keep
Field unchanged after planting. Teams, maps and player-clean refits
overlap. Intervals resample series at fixed predictions.

Stock transfers material, man advantage and clock alone. Route adds
whether a C4 is held, which side reaches each radar site first, nearby
resources, depletion and approach time vs the nominal deadline. Radar
nav length uses the same straight-line fallback as Grove. Speed 220
and 3.2s plant allowance approximate a deadline, not actual reach.
Same fits all these features directly on injuries with no transfer.
Matched controls retain the learned prior and adapt the injury model:
Other switches defender sites, Rotate reassigns the bomb among living
Ts, and Uniform distributes it across living attackers instead. Full
is Tanzanite with extra current gun data. These are spectator estimates.

Secondary after inspecting pilot subgroup results: Certain applies
Route only on reads with exactly one HP-compatible carrier.
Contrast adds one quarter of the Route-minus-Other probability
difference to Field, testing a weaker site correction without carrying
over the entire prior. None of these rules were chosen independently
of development results. No held scores are used for fitting.

Regular pauses have measured carrier identity. At the injury update,
cached Tanzanite records exact held status and holder HP, not identity.
Give equal weight to living attackers with matching HP, preferring the
impact holder if still consistent. If no match, share across the live
attackers. No use of subsequent damage or objective events. All routes
are estimated from the present, never from eventual plant location.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from grovegrid16 import routes
from history16 import development
from inletrole16 import common
from scipy.special import expit
from tanzanitevalue16 import OUT, SPLIT, boot, setup, v


def target(p, clock, dist, weight, other=False):
    n = len(p)
    live = p[:, :, 5] > 0
    seen = weight.sum(1) > 0
    x = dist.copy()
    if other:
        x[:, :, 5:] = dist[:, ::-1, 5:]
    score = np.exp(-x / 700) * live[:, None]
    value = (0.5 + 0.5 * np.sqrt(p[:, :, 5].clip(0) / 100)) * (0.5 + 0.5 * (p[:, :, 7] / 4500).clip(0, 1.5))
    power = score * value[:, None]
    left = (115 - clock).clip(0)
    late = np.exp(-left / 18)
    t = score[:, :, :5].sum(2)
    c = score[:, :, 5:].sum(2)
    armed = power[:, :, :5].sum(2) - power[:, :, 5:].sum(2)
    regular = np.c_[t.max(1), c.max(1), (t - c).max(1), (t - c).min(1), armed.max(1), armed.min(1), seen, seen * late]
    # Preserve multiple candidate identities until after computing the
    # closer site for each candidate. Avoid averaging their coordinates.
    near = x[:, :, :5].min(1)
    site = x[:, :, :5].argmin(1)
    ct = np.where(live[:, None, 5:], x[:, :, 5:], 1e5).min(2)
    row = np.arange(n)[:, None]
    reach = np.exp(-near / 650)
    advantage = np.tanh((ct[row, site] - near) / 600)
    deadline = expit(-(left[:, None] - 3.2 - near / 220) / 2)
    support = t[row, site] - reach
    guard = c[row, site]
    local = armed[row, site]
    lead = value[:, :5]
    roles = np.stack(
        [
            reach,
            advantage,
            support,
            guard,
            lead * reach,
            local,
            reach * advantage,
            reach * local,
            reach * late[:, None],
            deadline,
            deadline * local,
        ],
        2,
    )
    return np.c_[regular, (roles * weight[:, :5, None]).sum(1)]


def collect(z, x):
    d, h = development()[:2]
    pd.testing.assert_frame_equal(d, z["d"])
    raw = h[:, -1]
    sec = d.seconds.to_numpy()
    with np.load(OUT / "radargrid-local.npz") as f:
        dist = f["dist"][:, :, -1, :, 0]
        np.testing.assert_array_equal(f["live"], raw[:, :, 5] > 0)
    bomb = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :, 0].astype(float)
    assert bomb.sum(1).max() <= 1
    unplanted = z["pre"] & ((raw[:, :, 5] > 0).reshape(len(d), 2, 5).any(2).all(1))
    regular = target(raw, sec, dist, bomb)
    a = x["a"]
    r = x["r"]
    sign = (x["who"] < 5) * 2.0 - 1
    now = z["clock"][a] + 2
    liveplant = x["basic"][:, 3] > 0
    t = z["t"]
    with np.load(OUT / "refugegrid-local.npz") as f:
        cur = f["x"][t["e"][a], f["off"].searchsorted(128)]
    assert np.array_equal(cur[np.arange(len(a)), x["who"], 5] / 100, x["hp"])
    arena = pd.get_dummies(d["map"]).to_numpy(float)[r]
    local, width = common(cur, now, np.zeros((len(a), 2, 10)), np.zeros((len(a), 10), bool), arena)
    assert z["prior"].shape[1] == width
    local = local[:, :width]
    access = routes(d, r, cur[:, None])[:, 0].transpose(0, 2, 1)
    live = cur[:, :, 5] > 0
    ts = live & (np.arange(10) < 5)
    obj = x["blocks"]["objective"]
    held = (obj[:, 0] == 0) & ~liveplant
    hp = np.rint(100 * (1 - sign * obj[:, -1]))
    cand = ts & (cur[:, :, 5] == hp[:, None])
    with np.load(v.CACHE) as f:
        np.testing.assert_array_equal(t["clock"], f["tick"])
        old = f["fields"][a, :, 0].astype(bool)
    slot = np.where((old & cand).any(1)[:, None], old & cand, cand)
    slot = np.where(slot.any(1)[:, None], slot, ts)
    weight = slot / slot.sum(1)[:, None] * held[:, None]
    uniform = ts / ts.sum(1)[:, None] * held[:, None]
    peer = rotate(live)
    wrong = weight[np.arange(len(live))[:, None], peer] * live
    np.testing.assert_allclose(wrong.sum(1), held.astype(float))
    print(
        "preplant, held, ambiguous before/after, no match",
        sum(~liveplant),
        sum(held),
        sum(held & (cand.sum(1) > 1)),
        sum((weight > 0).sum(1) > 1),
        sum(held & ~cand.any(1)),
        flush=True,
    )
    variants = {
        k: target(cur, now, access, w, k == "other")
        for k, w in [("route", weight), ("other", weight), ("rotate", wrong), ("uniform", uniform)]
    }
    x.update(
        reg=regular,
        stock=local,
        role=variants,
        training=unplanted,
        ready=~liveplant,
        sign=sign,
        held=held,
        exact=held & (cand.sum(1) == 1),
        route=access,
        weight=weight,
    )
    assert np.isfinite(regular).all() and np.isfinite(local).all()


def run(z, x, s):
    d = z["d"]
    a = x["a"]
    y = x["target"]["win"]
    done = np.zeros(len(a))
    preds = {}
    source = d.win.to_numpy(float)
    mask = x["ready"]
    legal, check = v.splits(d, z["t"], s)
    pairs = v.folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    for m, (tr, te) in enumerate(zip(*pairs, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & ~(z["overlap"][np.unique(ids[te])].max(0)[ids] > 0)
        np.testing.assert_array_equal(tr[z["r"]], legal[m])
        np.testing.assert_array_equal(te[z["r"]], check[m])
        u, w = tr[x["r"]], te[x["r"]]
        done[w] += 1
        assert not (tr & te).any()
        base = np.c_[
            v.intercept(v.design(x["raw"], u)),
            0.6 * v.design(x["primary"], u),
            0.6 * v.design(x["support"]["preempt"], u),
            0.5 * v.design(x["extras"], u),
        ]
        val = {k: 0.45 * v.design(f, u) for k, f in x["blocks"].items()}
        field = np.c_[base, val["objective"], val["field"]]
        full = np.c_[field, val["combat"]]

        def save(k, p, w=w):
            preds.setdefault(k, np.zeros(len(a)))[w] = p

        b = v.fit(field[u], y[u], 125)
        standard = expit(field[w] @ b)
        save("field", standard)
        save("full", expit(full[w] @ v.fit(full[u], y[u], 125)))
        train = tr & x["training"]
        for use in [False, True]:
            q = np.c_[z["prior"], x["reg"]] if use else z["prior"]
            mu = q[train].mean(0)
            sd = q[train].std(0).clip(0.05)
            mat = v.intercept(((q[train] - mu) / sd).clip(-5, 5))
            beta = v.fit(mat, source[train], 100)
            options = x["role"] if use else dict(stock=None)
            for key, role in options.items():
                features = np.c_[x["stock"], role] if use else x["stock"]
                exact = ((features - mu) / sd).clip(-5, 5)
                anchor = (beta[0] + exact @ beta[1:]) * x["sign"] * mask
                if key == "route":
                    refit = np.c_[field, 0.45 * exact * x["sign"][:, None] * mask[:, None]]
                    local = expit(refit[w] @ v.fit(refit[u], y[u], 125))
                    save("same", np.where(mask[w], local, standard))
                    save("prior", np.where(mask[w], expit(anchor[w]), standard))
                delta = v.fit(field[u], y[u], 125, anchor[u])
                pred = expit(field[w] @ delta + anchor[w])
                save(key, np.where(mask[w], pred, standard))
    assert (done == 1).all()
    preds["certain"] = np.where(x["exact"], preds["route"], preds["field"])
    preds["contrast"] = (preds["field"] + 0.25 * (preds["route"] - preds["other"])).clip(0, 1)
    return preds


def main():
    assert (OUT / "tanzanitevalue-derived-local.npz").exists()
    z, x = setup()
    collect(z, x)
    y = x["target"]["win"]
    ix = np.arange(len(y))
    first = v.first(x["r"], x["tick"], -ix)
    late = (z["clock"][x["a"]] + 2 >= 65) & x["ready"]
    groups = dict(
        first=first,
        first_unique=first[x["exact"][first]],
        first_rest=first[~x["exact"][first]],
        ambiguous=ix[x["held"] & ~x["exact"]],
        all=ix,
        late=ix[late],
        early=ix[~late & x["ready"]],
        held=ix[x["held"]],
        unheld=ix[~x["held"] & x["ready"]],
        unique_hp=ix[x["exact"]],
        balanced=ix[x["samecount"]],
    )
    output = []
    for s in SPLIT:
        pred = run(z, x, s)
        for name, i in groups.items():
            if s != "strict" and name not in ("first", "all", "first_unique", "unique_hp"):
                continue
            ci = boot(x, i)
            for key, ref in [
                ("route", k) for k in ("field", "full", "same", "stock", "prior", "uniform", "rotate", "other")
            ] + [("stock", "field"), ("same", "field"), ("certain", "field"), ("contrast", "field")]:
                p, q = pred[key][i], pred[ref][i]
                b = (q - y[i]) ** 2
                e = (p - y[i]) ** 2
                output.append(
                    dict(
                        split=s,
                        scope=name,
                        model=key,
                        ref=ref,
                        n=len(i),
                        rounds=np.unique(x["r"][i]).size,
                        obs=y[i].mean(),
                        mean=p.mean(),
                        score=e.mean(),
                        base=b.mean(),
                        **ci(b - e),
                    )
                )
        print(s, [round(float(g["gain"]), 6) for g in output if g["split"] == s and g["scope"] == "first"], flush=True)
        if s == "strict":
            for ref in ["field", "rotate", "uniform"]:
                if ref == "uniform":
                    first = groups["first_unique"]
                i = first[np.abs(pred["route"] - pred[ref])[first].argmax()]
                print(
                    "case",
                    x["d"].iloc[x["r"][i]][["series", "demo", "round"]].to_dict(),
                    x["tick"][i],
                    x["who"][i],
                    z["clock"][x["a"][i]] + 2,
                    x["weight"][i],
                    x["exact"][i],
                    y[i],
                    {k: round(float(val[i]), 3) for k, val in pred.items()},
                    flush=True,
                )
    pd.DataFrame(output).to_csv(OUT / "anatasevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
