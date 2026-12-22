"""Prehnite. What is movement worth beyond the identity of survivors?

Fixed primary is strict injury-side round Brier of Flow vs Factor over
all development impacts. Keep Dioptase Factor casualty counts and the
Bayberry C4 pricing law. At each possible count, take half the log odds
change from adding predicted two-second movement to a win head already
given survivor identities through their impact-time resource and position
values. Approximate conditional mean effects on logits, not probabilities.
Within-count survival probabilities use Bastnasite Learn. Only the trained
head sees later labels; held telemetry stops at impact.

Accessibility to the Dioptase target is half soft proximity and half
presence within 650 directed route units. Forecast changes conditional on
survival from movement and current role bins fitted in the legal training
rows. Value changes by numerical advantage, movements of the current
carrier and kit players, and time urgency. No claim that the carrier
still has C4, the site is intended, or movement is causal. Swap/reverse
change approach at inference only. Flat suppresses all movement; Still
refits arrival bins without trend. Uniform makes each teammate survive
with the same probability at a given count.

Oracle rows are intentionally retrospective, never deployable forecasts.
Compare three refits at +2 and +5 s: actual casualty counts, also who
survives valued at frozen impact locations, also actual movement of those
survivors. Read positions at the last sampled frame through the horizon
or earlier round end; use previous valid poses at missing boundaries.
After initial results, compare further nonlethal damage and planting
information on these same retrospective labels. Wear adds how much HP
survivors lose overall, near the site or on the original C4 holder.
The Wear forecast takes Dioptase's expected health lost conditional on
survival and applies it unchanged in every compatible count state.
Plant is strictly oracle-only, adding knowledge of a completed plant
by the horizon and its interaction with remaining numbers. These are
headroom diagnostics under this specification, not optimal
bounds. Counts can disclose the end of a round, so the clean contrast is
Move vs Body at equal count and identity. No reserved data. Series
intervals treat forecasts as fixed, panels overlap.
"""

import numpy as np
import pandas as pd
from dioptasenet16 import path as factor
from dioptasevalue16 import (
    MATRIX,
    OUT,
    SETS,
    SPLIT,
    align,
    boot,
    estimate,
    groups,
    lines,
    path,
    prepare,
    routes,
    sample,
    v,
)
from scipy.special import expit, logit


def strength(distance):
    return 0.5 * (np.exp(-distance / 650) + (distance <= 650))


def targets(z, x):
    t = z["t"]
    ix = np.arange(len(z["r"]))[:, None]
    e = t["e"]
    with np.load(OUT / "refugegrid-local.npz") as f:
        off = f["off"]
        poses = f["x"]
        left = f["remaining"][e]
        planting = f["plant"][e] - t["clock"]
        assert np.all(planting > 0)
    labels = {}
    for h in (128, 320):
        alive = x["live"] & (t["dt"] > h)
        k = np.minimum(h, left)
        take = off.searchsorted(k, side="right") - 1
        sel = np.broadcast_to(take[:, None], alive.shape).copy()

        def lookup(sel=sel):
            return poses[e[:, None], sel, t["order"]]

        target = lookup()
        while (bad := alive & (target[:, :, 5] == 0)).any():
            sel[bad] -= 1
            assert np.all(off[sel] >= 0)
            target = lookup()
        gap = routes(z["d"], z["r"], target[:, None])[:, 0]
        gap = gap[ix, np.arange(10), x["site"][:, None]]
        if h == 128:
            np.testing.assert_array_equal(alive, x["survive"])
        fall = (x["live"] & ~alive).reshape(len(e), 2, 5).sum(2)
        labels[h] = dict(
            keep=alive,
            delta=(strength(gap) - strength(x["now"])) * alive,
            index=fall[:, 0] + 6 * fall[:, 1],
            gap=gap,
            plant=planting <= h,
            wear=(t["pos"][:, :, 3, 5] - target[:, :, 5]) * alive / 100.0,
        )
    return labels


def assets(z, x):
    t = z["t"]
    ix = np.arange(len(z["r"]))[:, None]
    with np.load(v.CACHE) as f:
        np.testing.assert_array_equal(t["clock"], f["tick"])
        hand, _, _, kit = f["fields"][ix, t["order"]].transpose(2, 0, 1)
    pos = t["pos"][:, :, 3]
    material = 0.5 * (pos[:, :, 5] / 100 + (pos[:, :, 7] / 5000).clip(0, 1.4))
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)[None]
    live = x["live"]
    late = np.exp(-((115 - z["clock"]).clip(0)) / 22)[:, None]
    gap = (z["count"][:, 0] - z["count"][:, 1])[:, None]
    access = strength(x["now"])
    local = (access * live * sign).sum(1)[:, None]
    one = np.ones_like(access)
    body = (
        np.stack(
            [
                3 * sign * access,
                3 * sign * material,
                3 * sign * hand,
                2 * sign * kit,
                3 * sign * hand * access,
                2 * sign * kit * access,
                2 * sign * access * late,
                access * gap,
                access * local,
            ],
            2,
        )
        * live[..., None]
    )
    movement = (
        np.stack(
            [
                6 * sign * one,
                3 * sign * material,
                6 * sign * hand,
                3 * sign * kit,
                4 * sign * late,
                2 * one * gap,
                2 * one * local,
                2 * sign * access,
                3 * sign * hand * late,
            ],
            2,
        )
        * live[..., None]
    )
    wear = np.stack([5 * sign * one, 3 * sign * access, 3 * sign * hand], 2) * live[..., None]
    return body, movement, hand & live, wear


def survival(z, s):
    with np.load(OUT / f"monazitegun-{s}-local.npz") as f:
        np.testing.assert_array_equal(z["t"]["e"], f["e"])
        law = f["law"].astype(float)
    with np.load(factor(s, "factor")) as f:
        np.testing.assert_array_equal(z["t"]["e"], f["e"])
        counts = f["count"].astype(float)
        v_hp = z["t"]["pos"][:, :, 3, 5] / 100.0
        loss = v_hp * (f["cost"] / (1 - f["death"]).clip(1e-7)).clip(0, 1)
        assert np.isfinite(loss).all()
    with np.load(path(s)) as f:
        np.testing.assert_array_equal(z["t"]["e"], f["e"])
        cost = f["cost"]
    counts /= counts.sum(1)[:, None]
    mass = law @ MATRIX
    assert (counts * (mass == 0)).sum(1).max() < 1.0e-7
    live = z["t"]["live"]
    # Compute conditional survival separately by slot from the fixed law.
    survive = np.empty((len(law), 36, 10))
    for k in range(36):
        mask = MATRIX[:, k] > 0
        survive[:, k] = live - (law[:, mask] @ SETS[mask]) / mass[:, k, None].clip(1e-70)
    size = z["count"][:, None, :]
    sizes = np.arange(36)
    amounts = np.stack([sizes % 6, sizes // 6], 1)
    remaining = (size - amounts[None]).clip(0)
    np.testing.assert_allclose(
        (survive.reshape(len(law), 36, 2, 5).sum(3) * counts[..., None]).sum(1),
        (remaining * counts[..., None]).sum(1),
        atol=1e-6,
    )
    uniform = live[:, None, :] * (remaining / size.clip(1)).repeat(5, axis=2)
    return counts, logit(cost.clip(1.0e-9, 1 - 1.0e-9)), survive, uniform, loss


def fit(z, x, labels, params, raw, grid, s):
    r, d, y = z["r"], z["d"], z["y"]
    n = len(r)
    body, motion, _, wear = params
    counts, anchor, survive, uniform, expected = survival(z, s)
    out = dict(factor=(counts * expit(anchor)).sum(1))
    obs = {}
    for h, lab in labels.items():
        # Conditional retrospective rows, never prediction inputs.
        margin = lab["keep"][:, :5].sum(1) - lab["keep"][:, 5:].sum(1)
        plant = z["side"] * lab["plant"]
        obs[h] = [
            grid[np.arange(n), lab["index"]],
            (body * lab["keep"][..., None]).sum(1),
            (motion * lab["delta"][..., None]).sum(1),
            (wear * lab["wear"][..., None]).sum(1),
            np.c_[4 * plant, 2 * margin * lab["plant"]],
        ]
    a, b = v.splits(d, z["t"], s)
    train, test = v.folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    support = dict(x, arrived=labels[128]["delta"])
    for k, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, w = tr[r], te[r]
        np.testing.assert_array_equal(a[k], u)
        np.testing.assert_array_equal(b[k], w)
        prior = v.offset(z, tr, False)
        design = v.intercept(v.design(raw, u))

        def save(name, value, w=w):
            if name not in out:
                out[name] = np.full(n, np.nan)
            out[name][w] = value

        moves = estimate(support, u, w)
        for h in [128, 320]:
            features = design
            coefs = []
            for name, component in zip(["count", "body", "move", "wear", "plant"], obs[h], strict=True):
                features = np.c_[features, component]
                beta = v.fit(features[u], y[u], 300, prior[u])
                coefs.append(beta)
                save("oracle_" + str(h) + "_" + name, expit(prior[w] + features[w] @ beta))
            if h != 128:
                continue
            _, static, extended, wound, _ = coefs
            cut = design.shape[1]
            stop = cut + grid.shape[-1]

            def price(beta, sv, offset, w=w, cut=cut, stop=stop, design=design, prior=prior):
                main = (prior[w] + design[w] @ beta[:cut])[:, None] + grid[w] @ beta[cut:stop]
                actor = body[w] @ beta[stop : stop + body.shape[2]]
                if offset is not None:
                    start = stop + body.shape[2]
                    end = start + motion.shape[2]
                    actor = actor + offset * (motion[w] @ beta[start:end])
                    if len(beta) > end:
                        actor += expected[w] * (wear[w] @ beta[end:])
                return main + np.einsum("ncp,np->nc", sv, actor)

            current = price(static, survive[w], None)
            save("matched", (counts[w] * expit(current)).sum(1))
            for name, value in dict(
                flow=moves["access"],
                still=moves["still"],
                reverse=moves["reverse"],
                swap=moves["swap"],
                flat=0.0,
                uniform=moves["access"],
            ).items():
                same = name != "uniform"
                sv = survive[w] if same else uniform[w]
                old = current if same else price(static, sv, None)
                changed = price(extended, sv, value)
                save(name, (counts[w] * expit(anchor[w] + 0.5 * (changed - old))).sum(1))
                if name == "flow":
                    save("adjusted", (counts[w] * expit(changed)).sum(1))
                    save("wear", (counts[w] * expit(anchor[w] + 0.5 * (price(wound, sv, value) - old))).sum(1))
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def main():
    z = v.setup()
    t = z["t"]
    z["mask"] = lines(align(t), "active").astype(bool)
    x = sample(z)
    target = targets(z, x)
    basis = assets(z, x)
    _, _, ctx, _, grid, _ = prepare(z)
    raw = np.c_[ctx, x["ctx"], basis[0].sum(1)]
    masks = groups(z)
    scopes = {k: masks[k] for k in ["all", "first_all", "multiple"]}
    scopes.update(
        held=np.flatnonzero(z["carried"]), late=np.flatnonzero(z["clock"] >= 90), border=np.flatnonzero(x["tight"])
    )
    stats = {k: boot(z, i) for k, i in scopes.items()}
    tests = [("flow", k) for k in ("factor", "still", "swap", "flat", "uniform", "reverse")] + [
        ("adjusted", "matched"),
        ("wear", "flow"),
        ("wear", "factor"),
    ]
    for h in ("128", "320"):
        p = "oracle_" + h + "_"
        tests.extend(
            [(p + "move", p + "body"), (p + "body", p + "count"), (p + "wear", p + "move"), (p + "plant", p + "wear")]
        )
    rows = []
    for s in SPLIT:
        pred = fit(z, x, target, basis, raw, grid, s)
        y = z["y"]
        for name, i in scopes.items():
            for key, ref in tests:
                if name not in ("all", "first_all") and (
                    s != "strict" or ref not in ["factor", "flat", "oracle_128_body", "oracle_320_body"]
                ):
                    continue
                a, b = pred[key][i], pred[ref][i]
                old = (b - y[i]) ** 2
                new = (a - y[i]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task="retrospective" if key.startswith("oracle") else "forecast",
                        model=key,
                        ref=ref,
                        n=len(i),
                        score=new.mean(),
                        baseline=old.mean(),
                        mean=a.mean(),
                        obs=y[i].mean(),
                        shift=abs(a - b).mean(),
                        **stats[name](old - new),
                    )
                )
        print(s, [(k, round(float(((v - y) ** 2).mean()), 7)) for k, v in pred.items()], flush=True)
        if s == "strict":
            for key, ref in [("flow", "flat"), ("oracle_320_move", "oracle_320_body")]:
                j = np.argmax(abs(pred[key] - pred[ref]))
                print(
                    key,
                    j,
                    z["d"].iloc[z["r"][j]][["series", "demo", "round"]],
                    t["clock"][j],
                    z["side"][j],
                    y[j],
                    t["order"][j],
                    x["site"][j],
                    basis[2][j],
                    x["now"][j].round(),
                    target[128]["gap"][j].round(),
                    target[320]["gap"][j].round(),
                    target[320]["keep"][j],
                    pred["factor"][j],
                    pred[ref][j],
                    pred[key][j],
                    flush=True,
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "prehnitevalue.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
