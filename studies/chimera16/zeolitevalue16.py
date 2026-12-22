"""Zeolite. Time-consistent changes to an already strong kill forecast.

Primary fixed before scoring. On every strict Yarrow development
update at a kill +32 ticks compare Orchid Chain to Revision. Hold
all earlier information, including Chain itself, fixed. Add half the
logit shift priced by the difference in team distributions of local
fight outcomes from the original Xenotime React to Yarrow Pivot.
Each survivor's first unique opposing firearm HP exchange within
two seconds has a direction and seven attacker fates over the two
seconds after that event. Counts by side and direction can overlap.
These are rolling windows, with no clock bin retained. Fit prices from
realized later events and win labels in permitted training games only.
No held predictions enter training. Series intervals hold the fitted
models fixed. Panels overlap. No causal conclusions.

Controls change the earlier law, the later law or the model component
being priced. Explore why living through a dangerous moment can
itself be an update. Ruby Race at the original kill predicts a first
numerical change by +32 against each team or neither. Learn the
conditional price of the two events on the full original training
cohort with controls. Then solve for a no-change logit whose mixture
reproduces the prior. Unlike Revision, this update directly uses
the qualifying unchanged roster. This is approximate. The absence
of a numerical change alone need not ensure an unchanged roster.

Damage uses pressure updates on the unchanged-roster training risk set.
Compare actual HP lost and divided attention in ticks 1..32 against
an estimate from the original controls. No end-time, earlier-held
or later-held prediction enters training. All clocks are weighted
equally. Scoring first uses earliest qualifying update per round.

Exploratory dose checks. Both sums the two half shifts for Damage
and Revision. Combined adds half the unchanged-roster update (Status).
Full doubles the corresponding shift, Moderate uses 75 percent
for both and Weighted 100 percent for Revision and 50 for Damage.
Known uses Damage and Status only. Swap exchanges the forecast side
of early change. Pressure retains only predicted fates with eventual
gun conversion, Contact only the others. Gain and Loss partition by
whether the original killer shares the participant's side. New_only
and Old_only center each law against a common projection from earlier
controls in eligible training rows. Late_prior compares against the
old forecast for ticks 32..128 given no earlier personal exchange.
This conditional reference is a sensitivity test, not an exact horizon
match. Roles prices the killer, allies, opponents facing that killer
and other opponents separately. Wrong cycles the killer role among
living allies for both held forecasts. The original kill tick in
the private archives precedes the forecast by 32 ticks.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from orchidvalue16 import design, evaluate, first, fit, intercept, observed, panel, predictors
from orchidvalue16 import read as dataset
from rubynet16 import targets as ruby_targets
from scipy.special import expit, logit
from yarrowprice16 import OUT, SPLITS, load, read, targets, update


def pack(q, hero):
    # Participant -> first-contact direction -> opposing slot -> fate.
    team = q.reshape(len(q), 2, 5, 2, 5, 7).sum((2, 4))
    r = np.arange(len(hero))
    s = hero // 5
    counts = np.stack([team[r, s], team[r, 1 - s]], axis=1)
    return counts.reshape(len(q), -1).astype(float)


def role(q, hero):
    a = q.reshape(len(q), 10, 2, 5, 7)
    foe = np.arange(10) // 5 != hero[:, None] // 5
    row = np.arange(len(q))
    total = a.sum(3)
    one = total[row, hero]
    allies = (total * (~foe)[:, :, None, None]).sum(1) - one
    vs = (a[row, :, :, hero % 5, :] * foe[:, :, None, None]).sum(1)
    other = (total * foe[:, :, None, None]).sum(1) - vs
    return np.stack([one, allies, vs, other], 1).reshape(len(q), -1).astype(float)


def fresh(z, s, key, i, raw=False):
    ref, p, w = read(z, s, key)
    np.testing.assert_array_equal(ref, i)
    a = p[:, :, :70] + p[:, :, 70:].reshape(len(i), 10, 3, 71)[:, :, :, :70].sum(2)
    return a if raw else pack(a, z["i"][i])


def previous(z, s, key, j, where, raw=False):
    kind = "ruby" if key == "race" else "xenotime"
    with np.load(OUT / f"{kind}net-{s}-{key}-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], j)
        np.testing.assert_array_equal(f["kills"], z["kills"][j])
        v = f["pred"][where, :-1]
    if kind == "ruby":
        margin = v[:, :240].reshape(len(v), 2, 5, 6, 4).sum((2, 3, 4))
        own = z["i"][j[where]] // 5
        a = np.arange(len(v))
        return np.c_[1 - margin.sum(1), margin[a, own], margin[a, 1 - own]].astype(float)
    a = v.reshape(len(v), 10, 141)[:, :, :140].reshape(len(v), 10, 2, 70)
    if raw:
        return a
    a = a.sum(2)
    return pack(a, z["i"][j[where]])


def repricing(offset, risk, p):
    # For each observed clock, match the earlier prior before revealing the branch.
    lo, hi = logit(p) - offset.max(1), logit(p) - offset.min(1)
    for _ in range(36):
        mid = (lo + hi) / 2
        small = (risk * expit(mid[:, None] + offset)).sum(1) < p
        lo = np.where(small, mid, lo)
        hi = np.where(small, hi, mid)
    np.testing.assert_allclose((risk * expit(mid[:, None] + offset)).sum(1), p, atol=2e-6)
    return mid - logit(p)


def evidence(z, a):
    # Side HP lost, opportunity for conversion, coordinated fire.
    x = a["x"][:, 1]
    r = np.arange(len(x))
    who = a["i"]
    team = who // 5
    hp = np.maximum(0, x[:, :, 5] - z["x"][:, 1, :, 5]) / 100
    hp *= x[:, :, 5] > 0
    damaged = hp.reshape(len(x), 2, 5)
    guns = z["hits"].sum(2).reshape(len(x), 2, 5, 5)
    num = (guns > 0).sum(2)[:, ::-1]
    danger = ((x[:, :, 5] > 0) & (z["x"][:, 1, :, 5] <= 35) & (hp > 0)).reshape(len(x), 2, 5)
    mat = np.stack([damaged.sum(2), damaged.max(2), (damaged > 0).sum(2), danger.sum(2), (num >= 2).sum(2)], 2)
    pool = np.c_[mat[r, team], mat[r, 1 - team], hp[r, who]]
    return pool


def solve(z, a, t, s, raw, ctrl, obs, truth, branch, hp):
    j, bank, _ = panel(a, *obs, raw, ctrl, s)
    where = z["active"][j]
    i = j[where]
    chain = bank["chain"][where]
    sign = a["sign"]
    won = np.where(sign > 0, a["frame"].win, 1 - a["frame"].win)
    base = np.where(sign[i] > 0, chain, 1 - chain)
    earlier = previous(z, s, "react", j, where, True)
    old = pack(earlier.sum(2), z["i"][i])
    future = fresh(z, s, "pivot", i, True)
    h = z["i"][i]
    other = rotate(z["live"][i])[np.arange(len(i)), h]
    expanded = role(np.eye(141, dtype="f")[t["code"]][:, :, :140].reshape(len(t["code"]), 10, 2, 70).sum(2), z["i"])
    shifts = dict(roles=role(future - earlier.sum(2), h), wrong=role(future - earlier.sum(2), other))
    cond = earlier[:, :, 1] / (1 - earlier[:, :, 0].sum(2, keepdims=True)).clip(0.00001)
    risk = previous(z, s, "race", j, where)
    new = fresh(z, s, "pivot", i)
    diff = dict(
        revision=new - old,
        parallel=fresh(z, s, "parallel", i) - old,
        direct=fresh(z, s, "direct", i) - old,
        earlier=new - previous(z, s, "base", j, where),
    )
    if s == "strict":
        for key in ("quiet", "still", "stale", "peer"):
            diff[key] = fresh(z, s, key, i) - old
    diff["late_prior"] = new - pack(cond, h)
    direct = np.c_[ctrl, update(z)]
    change = {
        k: np.zeros(len(i))
        for k in [
            *diff,
            *shifts,
            "gain",
            "loss",
            "contact",
            "pressure",
            "new_only",
            "damage",
            "hp",
            "status",
            "old_only",
        ]
    }
    marked = np.zeros(len(i))
    offsets = np.zeros((len(i), 3))
    for tr, te in zip(z["train"][s], z["test"][s], strict=True):
        use = tr & z["active"]
        initial = tr & a["active"]
        keep = te[i]
        if not keep.any():
            continue
        v = i[keep]
        marked[keep] += 1
        assert not np.intersect1d(z["r"][initial], z["r"][v]).size
        x = intercept(design(direct, use))[use]
        y = won[use]
        scales = truth[use].std(0).clip(0.08)
        q = (truth[use] - truth[use].mean(0)) / scales
        beta = fit(np.c_[x, q], y, 180)[-q.shape[1] :] / scales
        for k, m in diff.items():
            change[k][keep] = m[keep] @ beta
        sd = expanded[use].std(0).clip(0.08)
        values = (expanded[use] - expanded[use].mean(0)) / sd
        cost = fit(np.c_[x, values], y, 180)[-len(sd) :] / sd
        for k, f in shifts.items():
            change[k][keep] = f[keep] @ cost
        terms = (diff["revision"][keep] * beta).reshape(len(v), 2, 2, 7)
        change["gain"][keep] = terms[:, 0].sum((1, 2))
        change["loss"][keep] = terms[:, 1].sum((1, 2))
        change["contact"][keep] = terms[:, :, :, 0:2].sum((1, 2, 3))
        change["pressure"][keep] = terms[:, :, :, 2:].sum((1, 2, 3))

        # Approximate the expected values at the earlier state to separate
        # what was already in the forecast from the latest movement.
        u = intercept(design(ctrl, use))
        b = u[use]
        ridge = np.eye(b.shape[1]) * 180
        ridge[0, 0] = 0
        transform = u[v] @ np.linalg.solve(b.T @ b + ridge, b.T @ np.c_[truth[use], hp[use]])
        orig = transform[:, : len(beta)]
        change["new_only"][keep] = (new[keep] - orig) @ beta
        change["old_only"][keep] = (old[keep] - orig) @ beta
        phi = hp[use]
        scale = phi.std(0).clip(0.06)
        delta = (phi - phi.mean(0)) / scale
        price = fit(np.c_[b, delta], y, 180)[-phi.shape[1] :] / scale
        costs = (hp[v] - transform[:, len(beta) :]) * price
        change["damage"][keep] = costs.sum(1)
        change["hp"][keep] = costs[:, [0, 5]].sum(1)
        # Unchanged roster update is estimated on all active gun kills.
        controls = intercept(design(ctrl, initial))[initial]
        classes = np.eye(3)[branch[initial], 1:]
        features = np.c_[classes, classes[:, 0] * (a["left"][initial] == 1), classes[:, 1] * (a["right"][initial] == 1)]
        effect = fit(np.c_[controls, features], won[initial], 40)[-4:]
        offsets[keep, 1] = effect[0] + effect[2] * (a["left"][v] == 1)
        offsets[keep, 2] = effect[1] + effect[3] * (a["right"][v] == 1)
    np.testing.assert_array_equal(marked, 1)
    np.testing.assert_allclose(change["new_only"] - change["old_only"], change["revision"], atol=1e-7)
    change["status"] = repricing(offsets, risk, base)
    change["full_status"] = 2 * change["status"]
    change["full_revision"] = 2 * change["revision"]
    change["full_damage"] = 2 * change["damage"]
    change["both"] = change["damage"] + change["revision"]
    change["combined"] = change["damage"] + change["revision"] + change["status"]
    change["known"] = change["damage"] + change["status"]
    change["full_both"] = 2 * change["both"]
    change["weighted"] = change["damage"] + 2 * change["revision"]
    change["moderate"] = 1.5 * change["both"]
    change["swap"] = repricing(offsets, risk[:, [0, 2, 1]], base)
    final = {k: expit(logit(chain) + 0.5 * sign[i] * delta) for k, delta in change.items()}
    final["chain"] = chain
    assert np.all(z["tick"][i] == z["kills"][i, 1] + 32)
    np.savez(
        OUT / f"zeolitevalue-{s}-local.npz",
        idx=i,
        kills=z["kills"][i],
        base=chain,
        corrected=final["revision"],
        **final,
    )
    print("cached", s, len(i), flush=True)
    return i, final, risk


def score(z, a, rows, s, i, final, risk, hp):
    frame = z["frame"].iloc[i].reset_index(drop=True)
    opening = first(z["r"][i], z["tick"][i], -i)
    subsets = dict(all=np.arange(len(i)), first=opening, tied=np.flatnonzero(a["left"][i] == a["right"][i]))
    if s == "strict":
        subsets.update(
            damage=np.flatnonzero(hp[i, 0] + hp[i, 5] > 0),
            untouched=np.flatnonzero(hp[i, 0] + hp[i, 5] == 0),
            exposed=np.flatnonzero(risk[:, 0] < 0.75),
        )
    for name, g in subsets.items():
        tests = [
            ("chain", k) for k in ["revision", "damage", "status", "known", "combined", "both", "full_both", "weighted"]
        ]
        if name == "all":
            tests = (
                [("chain", k) for k in final if k != "chain"]
                + [(k, "revision") for k in ("parallel", "direct", "earlier", "new_only")]
                + [
                    ("swap", "status"),
                    ("known", "combined"),
                    ("wrong", "roles"),
                    ("revision", "roles"),
                    ("full_damage", "full_both"),
                    ("full_revision", "full_both"),
                    ("both", "full_both"),
                ]
            )
        b = len(rows)
        evaluate(
            rows,
            s,
            "kill",
            name,
            frame.iloc[g].reset_index(drop=True),
            frame.win.to_numpy(float)[g],
            {k: p[g] for k, p in final.items()},
            tests,
            np.ones(len(g)),
        )
        for row in rows[b : b + 5]:
            if name == "all":
                print(
                    s,
                    name,
                    row["model"],
                    *[round(row[k], 8) for k in ["base", "score", "gain", "low", "high"]],
                    flush=True,
                )
        if name == "all":
            for row in rows[b:]:
                if row["ref"] == "chain" and row["model"] in ("damage", "status", "known", "combined"):
                    print(
                        s,
                        row["model"],
                        *[round(row[k], 8) for k in ["base", "score", "gain", "low", "high"]],
                        flush=True,
                    )
    if s == "strict":
        for key in ["revision", "known"]:
            for k in np.argsort(-abs(final[key] - final["chain"]))[:3]:
                print(
                    "case",
                    key,
                    z["kills"][i[k]],
                    frame["map"].iat[k],
                    frame["round"].iat[k],
                    hp[i[k], [0, 5]],
                    risk[k],
                    final["chain"][k],
                    final[key][k],
                    frame.win.iat[k],
                    flush=True,
                )


def main():
    z, _ = load()
    a = dataset()
    np.testing.assert_array_equal(a["kills"], z["kills"])
    raw, ctrl = predictors(a)
    obs = observed(a)
    t = targets(z)
    truth = pack(np.eye(141, dtype="f")[t["code"]][:, :, :140].reshape(len(t["code"]), 10, 2, 70).sum(2), z["i"])
    label = ruby_targets(dict(a, live=a["x"][:, 1, :, 5] > 0))
    branch = np.where(label["lag"] <= 32, 1 + (label["victim"] // 5 != a["i"] // 5).astype(int), 0)
    assert not branch[z["active"]].any()
    hp = evidence(z, a)
    rows = []
    for s in SPLITS:
        np.testing.assert_array_equal(a["train"][s], z["train"][s])
        i, final, risk = solve(z, a, t, s, raw, ctrl, obs, truth, branch, hp)
        score(z, a, rows, s, i, final, risk, hp)
    pd.DataFrame(rows).to_csv(OUT / "zeolitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
