"""Osier. Reprice the change in five-second preplant mortality.

Fixed primary before scoring: replace versus Sumac Average, all strict
development pauses equally weighted. Replace adds Count_Nyssa minus
Count_Wake on log odds, retaining the original 15-second outcome bounds.
This estimates a marginal correction. It does not remove all tactical
knowledge embedded in any network. Wake is the frozen five-second death
head used in Sumac's upstream calculations. Turn its marginals into two
independent count laws. Nyssa instead imposes the held four-way balance
probability on its own product of slot probabilities. Price both with
the identical conditional ridge head trained as in Nyssaprice, using
observed training counts within each fold. No held forecast, outcome or
recalibration enters any fit. Compare naive logit stacking against Race,
holding balance constant, changing only balance, using an independent
Nyssa law, and pricing the share of equipment lost. Misassignment
cyclically rotates each side's Nyssa risk across living teammates. This
does not change its team count distribution. All other links are frozen.

Memory is an actual substitution for one component. Reconstruct Rowan's
online low-equipment residual from complete preceding rounds of the same
demo only. Include players with equipment below 3000 at that earlier
preplant pause. Use signed T minus CT expected deaths minus realized
deaths, times .10, divided by 20 plus summed Bernoulli variance.
Replace Wake with Nyssa for this update, then transport the change to
Sumac holding subsequent additive shifts fixed. Peer rotates mortality
within surviving teammates for that update. No_history removes this one
update only. This is local sensitivity, not an end-to-end refit.

Strict holds out event, both teams and map. The older teams and maps
panels have different training folds and are not combined. Core and
extra are disjoint strata of the same strict predictions. Review
balances series, rounds and pauses. Paired intervals resample series,
conditioning on fitted models. Development selections overlap, especially
for Sumac. All gains are Brier reductions. No confirmation or causal
claim. Count Brier sums all 36 cells. Slot averages per clock among
living players.

Account splits primary Brier improvement into standalone repricing,
change from scaling and clipping, and two overlap terms from changing
the starting forecast first to Credit, then Sumac. Each term has an
exact decomposition using retrospective round means and residuals.

After observing the primary decline, inspect the Common hybrid holding
Nyssa balance and using Wake only to assign individual deaths within
balance. Compare a cyclic living-teammate assignment and the arithmetic
mean with Nyssa as secondary checks. Weight each eligible clock equally,
then each eligible slot equally within it. Solo_player means the slot is
the last survivor on that side. Quiet means no possible sight, gun HP
or survivor shot in the current sight sample and last second of events.
The first20 audit selects the first clock per round with any living
slot risk >=.20 and names the highest, breaking ties by lower slot.
Keep misses including early ends. Timely requires at least one second
of warning and death by five. Lead is median seconds among hits.
"""

import numpy as np
import pandas as pd
from aldernet16 import folds
from birchflow16 import load
from gapfresh16 import rotate
from history16 import OUT, development
from irokobank16 import BANK
from jarrahvalue16 import odds
from larchearly16 import LINK
from merantibank16 import FILE
from merantivalue16 import predictors, prepare
from nyssaprice16 import equipment, reconcile, values
from order16 import weights
from rotateroute16 import bootstrap
from scipy.special import expit
from sumacbuy16 import evaluate


def previous(z, raw):
    f = z["frame"]
    start = z["g"]["first"]
    inv = z["g"]["group"]
    index = f.iloc[start].reset_index(drop=True)
    key = index.groupby(["series", "demo"], sort=False).ngroup().to_numpy()
    lo = np.unique(key, return_index=True)[1][key]
    np.testing.assert_array_equal(index["round"], np.arange(len(start)) - lo + 1)
    signed = np.where(np.arange(10) < 5, 1.0, -1.0)
    prior = {}
    for name, prob in raw.items():
        sums = np.c_[((prob - z["observed"]) * z["cheap"]) @ signed, (prob * (1 - prob) * z["cheap"]).sum(1)]
        block = np.add.reduceat(sums, start, axis=0)
        cumulative = np.vstack((np.zeros(2), np.cumsum(block, axis=0)))[:-1]
        num, var = (cumulative - cumulative[lo]).T
        prior[name] = 0.10 * num[inv] / (20 + var[inv])
        assert not prior[name][f["round"] == 1].any()
    return prior


def laws(z, d, h):
    r = z["r"]
    with np.load(OUT / "oakgrid-local.npz") as data:
        np.testing.assert_array_equal(r, data["r"])
        tr, te = folds(d, r, "strict")
        np.testing.assert_array_equal(tr, data["strict_train"])
        np.testing.assert_array_equal(te, data["strict_test"])
        core = data["teams_test"].any(0)
        np.testing.assert_array_equal(core, data["maps_test"].any(0))
        np.testing.assert_array_equal(~core, data["extra_test"].any(0))
        z["core"] = core
        dead = data["aux"][:, :, 1].astype(bool)
    with np.load(FILE) as data:
        np.testing.assert_array_equal(r, data["r"])
        np.testing.assert_array_equal(dead, data["lag"] < 999)
    z["observed"] = dead.astype(float)
    z["cheap"] = (h[r, -1, :, 7] < 3000) & z["live"]
    counts = dead.reshape(-1, 2, 5).sum(2)
    code = counts[:, 0] * 6 + counts[:, 1]
    with np.load(BANK) as t:
        np.testing.assert_array_equal(r, t["r"])
        power = t["kit"][:, :, 2].reshape(-1, 2, 5) * z["live"].reshape(-1, 2, 5)
    power = power / power.sum(2, keepdims=True).clip(min=0.5)
    price, coef = values(d, z, predictors(z)["race"], code, (power * dead.reshape(-1, 2, 5)).sum(2), "strict")
    (v,) = load("nyssanet-strict-full", r, "pred")
    v = v.astype(float)
    (fate,) = load("wakesite-strict-readout", r, "fate")
    live = z["live"]
    wake = fate[:, :, 0].astype(float) * live
    slot = v[:, 77:87]
    peer = rotate(live)
    rotated = np.take_along_axis(slot, peer, axis=1) * live
    law = reconcile(v, live, slot)
    ref = reconcile(v, live, wake)
    wrong = reconcile(v, live, rotated)
    np.testing.assert_allclose(law["weight"], wrong["weight"], atol=1.0e-9)
    actual = law["death"]
    np.testing.assert_allclose(wrong["death"], np.take_along_axis(actual, peer, axis=1) * live, atol=1.0e-9)
    memory = previous(z, dict(wake=wake, nyssa=actual, wrong=wrong["death"]))

    def value(law, balanced, gear=False):
        score = price["gear"] + equipment(law, power, coef) if gear else price["count"]
        return (expit(score) * law["weight" if balanced else "base"]).sum(1)

    p = dict(
        wake=value(ref, False),
        nyssa=value(law, True),
        independent=value(law, False),
        common=value(ref, True),
        gear_wake=value(ref, False, True),
        gear_nyssa=value(law, True, True),
        gear_wrong=value(wrong, True, True),
        race=load("merantivalue-strict", r, "win")[0],
    )
    held, weights0, hit = load("nyssaprice", r, "win", "weight", "death")
    np.testing.assert_allclose(p["nyssa"], held, atol=1.0e-8)
    np.testing.assert_allclose(law["weight"], weights0, atol=1.0e-8)
    np.testing.assert_allclose(actual, hit, atol=1.0e-8)
    yc = np.eye(36)[code]
    loss = {}
    for key, slotpred, count in (
        ("wake", wake, ref["base"]),
        ("nyssa", actual, law["weight"]),
        ("raw", slot, law["base"]),
        ("common", ref["death"], ref["weight"]),
    ):
        loss[key] = dict(
            slot=((z["observed"] - slotpred) ** 2 * live).sum(1) / live.sum(1), count=((yc - count) ** 2).sum(1)
        )
    with np.load(FILE) as g:
        np.savez(
            OUT / "osiervalue-local.npz",
            r=r,
            live=live,
            wake=wake,
            weight=ref["weight"],
            death=ref["death"],
            nyssa=actual,
            lag=g["lag"],
        )
    return p, memory, loss


def tactical(z, d, rows):
    from zephyrflow16 import calibrate

    r = z["r"]
    with np.load(OUT / "osiervalue-local.npz") as t:
        np.testing.assert_array_equal(t["r"], r)
        rates = {k: t[k] for k in ("wake", "nyssa", "death")}
        lag = t["lag"]
    live = z["live"]
    assert ((lag < 999) == z["observed"]).all()
    rates["rotated"] = np.take_along_axis(rates["death"], rotate(live), axis=1) * live
    rates["mean"] = (rates["death"] + rates["nyssa"]) / 2
    with np.load(BANK) as t:
        quiet = (
            ~t["state"][..., 9].any((1, 2))
            & ~((t["action"][..., [0, 4]].sum(2) * live).any(1))
            & ~t["action"][..., [2, 3, 6, 7]].any((1, 2))
        )
    n = len(r)
    size = live.reshape(n, 2, 5).sum(2)
    solo = np.repeat(size == 1, 5, axis=1)
    masks = dict(
        all=live,
        solo_player=solo & live,
        multiple=~solo & live,
        carrier=z["c"],
        quiet=quiet[:, None] & live,
        full=live.all(1)[:, None] & live,
        extra=~z["core"][:, None] & live,
        core=z["core"][:, None] & live,
    )
    for scope, mask in masks.items():
        idx = mask.any(1)
        ci = bootstrap(d, r[idx])
        y = z["observed"]
        scale = mask.sum(1)
        w = (mask / scale.clip(min=1)[:, None])[mask] / idx.sum()
        assert np.isclose(w.sum(), 1)
        cost = {k: (mask * (v - y) ** 2).sum(1)[idx] / scale[idx] for k, v in rates.items()}
        cal = {k: calibrate(y[mask], v[mask], w) for k, v in rates.items()}
        for ref in ("wake", "nyssa", "rotated", "mean"):
            q = "death"
            rows.append(
                dict(
                    split="strict",
                    policy="clock",
                    scope=scope,
                    task="hybrid",
                    n=idx.sum(),
                    opportunities=mask.sum(),
                    ref=ref,
                    model="common",
                    base=cost[ref].mean(),
                    score=cost[q].mean(),
                    base_mean=cal[ref]["mean"],
                    mean=cal[q]["mean"],
                    obs=cal[q]["rate"],
                    ece=cal[q]["ece10"],
                    base_ece=cal[ref]["ece10"],
                    **ci(cost[ref] - cost[q]),
                )
            )
    group = z["g"]["group"]
    focus = np.arange(n)
    for name, risk in rates.items():
        slot = risk.argmax(1)
        high = risk[focus, slot] >= 0.20
        ix = np.flatnonzero(high)
        ix = ix[np.unique(group[ix], return_index=True)[1]]
        assert live[ix, slot[ix]].all()
        p = risk[ix, slot[ix]]
        tick = lag[ix, slot[ix]]
        hit = tick <= 320
        assert hit.any()
        rows.append(
            dict(
                split="strict",
                policy="first20",
                scope="all",
                task="call",
                n=len(ix),
                rounds=len(z["g"]["first"]),
                model="common" if name == "death" else name,
                obs=hit.mean(),
                mean=p.mean(),
                hits=hit.sum(),
                misses=(~hit).sum(),
                timely=(hit & (tick >= 64)).sum(),
                lead=np.median(tick[hit]) / 64,
            )
        )
        print(name, len(ix), hit.sum(), (hit & (tick >= 64)).sum(), flush=True)


def bank(z, p, memory, policy):
    r = z["r"]

    def fetch(k, *names):
        return load(k + "-strict-" + policy, r, *names)

    (sumac,) = fetch("sumacblend", "average")
    credit, online = fetch("rowanblend", "credit", "online")
    (offset,) = fetch("rowanstart", "offset")
    bounds = fetch("yarnflow", "relay_none")[0] @ LINK

    def clip(p):
        return p.clip(bounds[:, 3], 1.0 - bounds[:, 2])

    np.testing.assert_allclose(offset, memory["wake"], atol=1.0e-7)
    np.testing.assert_allclose(online, clip(credit + memory["wake"]), atol=1.0e-7)
    np.testing.assert_allclose(clip(sumac), sumac)

    def transfer(a, b, anchor=sumac):
        return clip(expit(odds(anchor) + odds(p[a]) - odds(p[b])))

    def past(key):
        return clip(sumac + clip(credit + memory[key]) - online)

    out = dict(
        sumac=sumac,
        replace=transfer("nyssa", "wake"),
        stack=transfer("nyssa", "race"),
        balanced=transfer("common", "wake"),
        slots=transfer("nyssa", "common"),
        independent=transfer("independent", "wake"),
        gear=transfer("gear_nyssa", "gear_wake"),
        rotated=transfer("gear_wrong", "gear_wake"),
        credit=credit,
        credit_replace=transfer("nyssa", "wake", credit),
        memory=past("nyssa"),
        peer=past("wrong"),
        no_history=clip(sumac + credit - online),
        wake=p["wake"],
        nyssa=p["nyssa"],
    )
    np.testing.assert_allclose(sumac, past("wake"), atol=1.0e-7)
    return out


def decompose(rows, z, d, out):
    """Exact accounting for the change in gain between two anchors.

    For a Brier forecast p and additive move d, the improvement equals
    d(2y-2p-d). First change the move, then the anchor. Split each cross
    product exactly into a within-round and between-round term. Round
    means here are only retrospective, never a forecast or calibration.
    """
    y = z["targets"]["win"]
    wake = out["wake"]
    credit = out["credit"]
    sumac = out["sumac"]
    old = out["nyssa"] - wake
    new = out["replace"] - sumac
    pieces = dict(
        standalone=(old, 2 * (y - wake) - old),
        scale=(new - old, 2 * (y - wake) - new - old),
        through_credit=(-2 * new, credit - wake),
        after_credit=(-2 * new, sumac - credit),
        primary=(new, 2 * (y - sumac) - new),
    )
    group = z["g"]["group"]
    cnt = np.bincount(group)

    def components(a, b):
        between = (np.bincount(group, a) / cnt) * (np.bincount(group, b) / cnt)
        full = a * b
        return dict(total=full, between=between[group], within=full - between[group])

    effects = {k: components(*v) for k, v in pieces.items()}
    ci = bootstrap(d, z["r"])
    for term in ("total", "between", "within"):
        total = effects["primary"][term]
        np.testing.assert_allclose(sum(v[term] for k, v in effects.items() if k != "primary"), total, atol=1.0e-10)
        for k, effect in effects.items():
            rows.append(
                dict(split="strict", policy="clock", scope=term, task="account", model=k, n=len(y), **ci(effect[term]))
            )


def main():
    d, h = development()[:2]
    z = prepare(d)
    p, memory, loss = laws(z, d, h)
    rows = []
    scopes = dict(
        all=np.arange(len(z["r"])),
        core=np.flatnonzero(z["core"]),
        extra=np.flatnonzero(~z["core"]),
        entry=z["g"]["first"],
        solo=np.flatnonzero(z["live"].reshape(-1, 2, 5).sum(2).min(1) == 1),
        full=np.flatnonzero(z["live"].all(1)),
    )
    for policy in ("clock", "review"):
        out = bank(z, p, memory, policy)
        if policy == "clock":
            decompose(rows, z, d, out)
        for scope, ix in scopes.items():
            if policy == "review" and scope != "all":
                continue
            frame = z["frame"].iloc[ix].reset_index(drop=True)
            w = weights(frame) if policy == "review" else np.ones(len(ix))
            tests = [("sumac", "replace"), ("sumac", "stack"), ("stack", "replace"), ("sumac", "memory")]
            if scope == "all":
                tests.extend(
                    [
                        ("sumac", k)
                        for k in ("balanced", "slots", "independent", "gear", "rotated", "peer", "no_history")
                    ]
                )
                tests.extend([("peer", "memory"), ("rotated", "gear"), ("credit", "credit_replace"), ("wake", "nyssa")])
            evaluate(
                rows,
                "strict",
                policy,
                scope,
                frame,
                z["targets"]["win"][ix],
                {k: v[ix] for k, v in out.items()},
                tests,
                w,
            )
            for rec in rows[-len(tests) :]:
                delta = out[rec["model"]][ix] - out[rec["ref"]][ix]
                rec["rms"] = np.sqrt(np.average(delta**2, weights=w))
                if policy == "clock" and (scope == "all" or (rec["model"] == "replace" and rec["ref"] == "sumac")):
                    print(
                        scope,
                        rec["ref"],
                        rec["model"],
                        *(round(rec[k], 8) for k in ("base", "score", "gain", "low", "high")),
                        flush=True,
                    )
            if policy == "clock":
                ci = bootstrap(d, z["r"][ix])
                for task in ("slot", "count"):
                    a = loss["nyssa"][task][ix]
                    for ref in ("wake", "raw", "common"):
                        b = loss[ref][task][ix]
                        rows.append(
                            dict(
                                split="strict",
                                policy=policy,
                                scope=scope,
                                task=task,
                                ref=ref,
                                model="nyssa",
                                n=len(ix),
                                base=b.mean(),
                                score=a.mean(),
                                **ci(b - a),
                            )
                        )
    tactical(z, d, rows)
    table = pd.DataFrame(rows)
    for col in (
        "n",
        "rounds",
        "series",
        "up",
        "demo_up",
        "demos",
        "changed",
        "changed_rounds",
        "hits",
        "misses",
        "timely",
        "opportunities",
        "improved",
    ):
        table[col] = table[col].astype("Int64")
    table.to_csv(OUT / "osiervalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
