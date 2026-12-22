"""Bastnasite. Reprice the roster after each possible firefight.

Fixed primary: strict injured-side win Brier for Project vs Ledger,
using the same Allanite Plain count law at every injury. Development
spectator only. Ledger is the fitted Allanite conversion. Project
refits a low dimensional conversion with an offset learned on ordinary
preplant clocks. For each possible pair of 2s casualty counts, estimate
who is missing first by current HP, recent fire and incoming aim.
Evaluate the ordinary roster offset again on those hypothetical teams.
This is a risk ranking, not a prediction of named losses. No future
telemetry, survivor filtering or evaluation probabilities enter fitting.
Use actual future counts only in the training fold. All tactical inputs
stop at impact, including the injury and any fatality on the same tick.

Static uses the same fit but the impact offset throughout. Reverse
removes the least exposed first. Equal removes an equal fraction of
each player's resource value. Direct uses this compact roster and
context but no future counts. These control for context restriction.
All clocks are retained. Repeated samples cluster in series. Fixed
prediction intervals omit training and selection uncertainty.

Exploratory follow-up after the first contrast. Route only after an
earlier qualifying hit in the same round; simultaneous first hits stay
on Ledger. Also test transferring just the probability shift from
replacing Viburnumstart with Plain into Bayberry's stronger Bay,
using a half response on the first tick like Bay. This is a first-order
approximation. The additive correction can hit [0,1] boundaries.
Compare the identical substitution at Ledger and with no phase gate.
Average is a plain equal blend of Bay and Project. None learns from
held outcomes. Hard forces a win or loss on projected single-team
wipe, a heuristic given possible planting during the next two seconds.
After examining the largest Bay update, Damp halves the full shift
at every impact. Ledger_damp repeats with Ledger prices to separate
the benefit of shrinkage from any specific effect of revaluing assets.
"""

import numpy as np
import pandas as pd
from allaniteforce16 import path
from allaniteledger16 import cached
from allanitescore16 import OUT, SPLIT, bank, boot, groups, read, v


def prepare(z):
    t = z["t"]
    n = len(z["r"])
    live = t["live"]
    pos = t["pos"][:, :, 3].astype(float)
    hp, armor, gear = pos[:, :, 5:8].transpose(2, 0, 1)
    strength = (0.6 + 0.4 * np.sqrt(hp.clip(0) / 100)) * (0.5 + 0.5 * (gear / 4500).clip(0, 1.4))
    idx = np.arange(10)
    other = idx[:, None] // 5 != idx // 5
    valid = other & live[:, :, None] & live[:, None, :]
    danger = (t["geom"][:, 3, :, :, 6] * valid).max(1)
    fire = t["signal"][:, :, 2:4, 0].max(2)
    exposure = danger + 0.45 * (1 - hp / 100) + 0.2 * fire
    stock = (np.stack([hp, armor, gear, gear >= 3000, strength], -1) * live[..., None]).reshape(n, 2, 5, 5)
    count = z["count"]
    # All 36 casualty alternatives in injured-side order.
    loss = np.arange(36)
    fallen = np.stack([loss % 6, loss // 6], 1)
    left = (count[:, None] - fallen).clip(0)
    nt, nc = np.where(z["side"][:, None, None] > 0, left, left[:, :, ::-1]).transpose(2, 0, 1)
    total = (nt + nc).clip(1)
    delta = nt - nc
    draw = z["side"][:, None]
    late = np.exp((np.minimum(z["clock"], 115) - 115) / 16)[:, None]
    gap = np.minimum(nt, nc)
    methods = {}
    for key, score in [("project", exposure), ("reverse", -exposure), ("equal", None)]:
        if score is None:
            survivors = stock.sum(2)[:, None] * left[..., None] / count[:, None, :, None].clip(1)
        else:
            rank = np.where(live, -score, np.inf).reshape(n, 2, 5).argsort(2).argsort(2)
            mesh = rank[:, None] >= fallen[None, :, :, None]
            survivors = np.einsum("nsij,nijk->nsik", mesh, stock)
        vals = (survivors[:, :, 0] - survivors[:, :, 1]) * draw[..., None]
        mean = survivors[:, :, :, 2] / left.clip(1)
        mt, mc = np.where(draw[:, :, None] > 0, mean, mean[:, :, ::-1]).transpose(2, 0, 1)
        mat = vals[:, :, -1]
        # Mutate only the material-related columns of inletrole16.common.
        sub = np.stack(
            [
                nt,
                nc,
                delta,
                delta / total,
                np.tanh(delta),
                *vals[:, :, :4].transpose(2, 0, 1),
                mt,
                mc,
                gap,
                mat,
                mat / total,
                np.tanh(mat),
                delta * np.minimum(mt, mc),
                delta * gap,
                late * nt,
                late * nc,
            ],
            -1,
        )
        cols = np.r_[0:12, 15:22]
        np.testing.assert_allclose(sub[:, 0], z["exact"][:, cols], atol=1.0e-4)
        methods[key] = sub.astype("f")

    # Modest context shared by all price models and direct.
    def team(a):
        return (a * live).reshape(n, 2, 5).sum(2)

    side = z["side"]
    i = np.arange(n)
    a, b = t["hero"], t["threat"]
    n0, n1 = count.T
    active = z["mask"].sum(1)
    obj = z["source"]["objective"][:, z["source"]["context"].shape[1] :]
    prior = np.full(z["r"].max() + 1, np.inf)
    np.minimum.at(prior, z["r"], t["clock"])
    early = prior[z["r"]] == t["clock"]
    context = np.c_[
        side,
        n0,
        n1,
        team(hp) / 100,
        team(gear) / 4500,
        z["clock"],
        late * draw,
        z["fatal"],
        hp[i, a],
        hp[i, b],
        danger[i, a],
        danger[i, b],
        team(danger),
        team(fire),
        active,
        early,
        early * side,
        early * (n0 - n1),
        obj,
    ]
    losses = z["loss"].reshape(n, 2, 5).sum(2).astype(int)
    state = losses[:, 0] + 6 * losses[:, 1]
    assert (losses <= count).all()
    prices = v.count_grid(count)
    # Low numbers and late attacking deadlines can change the value of a kill.
    swing = (fallen[:, 1] - fallen[:, 0])[None]
    phase = np.stack(
        [swing * late * 3, swing * draw, swing * early[:, None], swing * (~z["carried"][:, None]) * draw], -1
    )
    return methods, cols, context, state, np.concatenate([prices, phase], 2), early


def fit(z, s, part):
    sub, cols, ctx, state, features, early = part
    n = len(state)
    table, direct = cached(z, s)
    law = read(z, s, "plain", path)["count"]
    ok = read(z, s, "original")["count"]
    ledger = (table * law).sum(1)
    out = dict(ledger=ledger, baseline=direct)
    for key in ["project", "reverse", "equal", "static", "direct", "original", "no_phase", "hard"]:
        out[key] = np.full(n, np.nan)
    train, test = v.folds(z["d"], np.arange(len(z["d"])), "strict" if s == "clean" else s)
    split, held = v.splits(z["d"], z["t"], s)
    r = z["r"]
    y = z["y"]
    c = z["count"]
    observed = features[np.arange(n), state]
    for f, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & ~(z["overlap"][np.unique(ids[te])].max(0)[ids] > 0)
        u, w = tr[r], te[r]
        np.testing.assert_array_equal(u, split[f])
        np.testing.assert_array_equal(w, held[f])
        assert not (u & w).any()
        before = tr & z["pre"]
        raw = z["prior"][before]
        mu = raw.mean(0)
        sd = raw.std(0).clip(0.05)
        coef = v.fit(v.intercept(((raw - mu) / sd).clip(-5, 5)), z["d"].win.to_numpy(float)[before], 100)
        origin = ((z["exact"] - mu) / sd).clip(-5, 5)
        side = z["side"]
        logit = coef[0] + origin @ coef[1:]
        impact = side * logit
        base = logit - origin[:, cols] @ coef[1:][cols]

        def projected(values, sel, base=base, side=side, mu=mu, sd=sd, coef=coef):
            transformed = ((values - mu[cols]) / sd[cols]).clip(-5, 5)
            b = base[sel]
            t = side[sel]
            if values.ndim == 3:
                b, t = b[:, None], t[:, None]
            return (b + transformed @ coef[1:][cols]) * t

        x = v.intercept(v.design(ctx, u))
        x0, x1 = x[u], x[w]
        out["direct"][w] = v.expit(impact[w] + x1 @ v.fit(x0, y[u], 300, impact[u]))
        for key in ("project", "reverse", "equal", "static", "no_phase"):
            m = 8 if key == "no_phase" else features.shape[-1]
            if key == "static":
                off0, off1 = impact[u], impact[w, None]
            else:
                vals = sub["project" if key == "no_phase" else key]
                off0 = projected(vals[u, state[u]], u)
                off1 = projected(vals[w], w)
                np.testing.assert_allclose(off1[:, 0], impact[w], atol=1.0e-4)
            beta = v.fit(np.c_[x0, observed[u, :m]], y[u], 300, off0)
            prices = v.expit(off1 + (x1 @ beta[:-m])[:, None] + features[w, :, :m] @ beta[-m:])
            out[key][w] = (prices * law[w]).sum(1)
            if key == "project":
                out["original"][w] = (prices * ok[w]).sum(1)
                left, right = c[w].T
                k = np.arange(36)
                ours = k % 6 == left[:, None]
                theirs = k // 6 == right[:, None]
                out["hard"][w] = (np.where(ours ^ theirs, theirs, prices) * law[w]).sum(1)
    for p in out.values():
        assert np.isfinite(p).all()
    out["mix"] = (out["project"] + ledger) * 0.5
    out["route"] = np.where(early, ledger, out["project"])
    with np.load(OUT / f"bayberryvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        bay = f["bay"]
    out["bay"] = bay
    weight = np.where(early, 0.5, 1.0)
    shift = out["project"] - out["original"]
    out["transfer"] = (bay + weight * shift).clip(0, 1)
    out["full_transfer"] = (bay + shift).clip(0, 1)
    out["ledger_transfer"] = (bay + weight * (ledger - (table * ok).sum(1))).clip(0, 1)
    out["damp"] = (bay + 0.5 * shift).clip(0, 1)
    out["ledger_damp"] = (bay + 0.5 * (ledger - (table * ok).sum(1))).clip(0, 1)
    out["average"] = 0.5 * (out["project"] + bay)
    if s == "strict":
        for i in (np.argmax(shift), np.argmin(shift)):
            print(
                "example",
                i,
                z["d"].iloc[r[i]][["series", "demo", "round"]],
                z["t"]["clock"][i],
                c[i],
                z["t"]["i"][i],
                z["t"]["j"][i],
                z["clock"][i],
                bay[i],
                out["damp"][i],
                z["t"]["dt"][i],
                y[i],
                flush=True,
            )
        k = np.argmax(abs(shift * weight))
        print(
            "largest transfer",
            k,
            z["d"].iloc[r[k]][["series", "demo", "round"]],
            z["t"]["clock"][k],
            c[k],
            y[k],
            z["t"]["i"][k],
            z["t"]["j"][k],
            z["clock"][k],
            bay[k],
            out["transfer"][k],
            law[k].reshape(6, 6).round(3),
            ok[k].reshape(6, 6).round(3),
            flush=True,
        )
    return out


def main():
    z = bank()
    p = prepare(z)
    scopes = groups(z)
    scopes = {k: scopes[k] for k in ["all", "first_all", "active", "empty"]}
    scopes.update(
        later=np.where(~p[-1])[0], thin=np.where(z["count"].min(1) <= 2)[0], late=np.where(z["clock"] >= 90)[0]
    )
    stats = {k: boot(z, i) for k, i in scopes.items()}
    rows = []
    for s in SPLIT:
        pred = fit(z, s, p)
        y = z["y"]
        print(s, [(k, round(((v - y) ** 2).mean(), 7)) for k, v in pred.items()], flush=True)
        for scope, i in scopes.items():
            for key, prob in pred.items():
                if key == "ledger" or (
                    scope not in ("all", "first_all", "later")
                    and key not in ("project", "static", "direct", "transfer")
                ):
                    continue
                err = (prob[i] - y[i]) ** 2
                if key in ("average", "transfer", "full_transfer", "ledger_transfer", "damp", "ledger_damp"):
                    refs = ["bay"] + (
                        ["transfer"] if key == "ledger_transfer" else ["damp"] if key == "ledger_damp" else []
                    )
                elif key in ("reverse", "equal", "original", "no_phase", "hard", "static", "direct"):
                    refs = ["project"]
                else:
                    refs = ["ledger"]
                for ref in refs:
                    old = (pred[ref][i] - y[i]) ** 2
                    bucket = np.minimum((prob[i] * 10).astype(int), 9)
                    ece = abs(np.bincount(bucket, weights=prob[i] - y[i])).sum() / len(i)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            model=key,
                            ref=ref,
                            n=len(i),
                            brier=err.mean(),
                            reference=old.mean(),
                            mean=prob[i].mean(),
                            target=y[i].mean(),
                            ece=ece,
                            **stats[scope](old - err),
                        )
                    )
        if s == "strict":
            k = np.argmax(abs(pred["ledger"] - pred["project"]))
            print(
                z["d"].iloc[z["r"][k]][["series", "demo", "round"]],
                z["t"]["clock"][k],
                z["count"][k],
                y[k],
                pred["ledger"][k],
                pred["project"][k],
            )
    pd.DataFrame(rows).to_csv(OUT / "bastnasitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
