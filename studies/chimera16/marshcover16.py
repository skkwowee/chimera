"""Two-sided trades predicted at nonlethal injury in held development demos.

A shot V and both survive the injury tick. Each has a teammate alive
and V has one within 1600 units of A. Use the jettycover16 cohort of
new preplant injuries with no enemy firearm hit to V for 64 ticks.
Overlapping observations may refer to the same fight. Refund means A now kills V and a teammate H of V kills A.
Punish means V kills A and a teammate J of A kills V. Both must be
opposing firearm deaths, strictly ordered at +1..128 ticks relative to
the injury, second killer alive at end of that tick. Same-tick deaths,
other dual deaths and short rounds remain in the sample. None of the
labels is required for inclusion. The label refers to the observed
sequence, without attributing motives, perception, or causal effects.

Fit the two ordering probabilities among dual fatalities in training.
Rescale only where the two binary probabilities would sum above one.
Supply dual mortality using held 2s grovenet risks transported to the
odds ratio of held estuaryhelp joint estimates. Independent holds the
same two risks but discards their dependence. Direct forecasts each
trade without this factorization. Gate estimates either trade directly
and then estimates order among trades in training. Hybrid averages
gate and direct at equal weight. Chain predicts which focal player
kills the other and then the presence of a trade conditional on this
in training. Flat controls test cue and assignment in direct forecasts.
Compare own and opposing support
geometry, rotated headings, stale poses and step/fire interactions in
both directions using jettycover16's cutoff features. Pair retains
non-angular information about the supporting players. Cue interacts
activity in ticks -63..-32 with changes through impact. Placebo swaps
the emitter. These are event proxies only and steps can be missing.

Fit branch values to actual outcomes only in training, averaging at
forecast using predicted probabilities. Include other casualty counts
as a separate benchmark using independent held player risks for the
eight remaining players. Origin further splits the one-death outcomes
by whether the other focal player scored that kill, conditional only in
training. Chain_value instead averages over the four focal sequences
and the remaining cases, discarding all other focal fate information.
Chain_plain ignores trades after the first focal frag. Primary win endpoint is T victory. First is
chronological per round. Alerts take the first threshold crossing per
round. Either-alert lead32 requires the correct ordering and second
death at least 32 ticks out. Named32 also requires the right ally. Conditional dual scores are retrospective.
Strict exclusions of both teams, event and map. Equal series then round
then episode weights. Paired bootstrap intervals hold predictions fixed.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from estuaryvalue16 import standard
from havenbomb16 import logistic
from history16 import OUT, development
from inletrole16 import fit, intercept
from jettycover16 import data, design
from leanwarn16 import first
from order16 import weights
from scipy.special import expit


def setup(z, risk):
    a, v = z["i"], z["j"]
    u = np.arange(len(v))
    rev = dict(z, i=v, j=a, ours=~z["ours"], guard=z["ours"] & z["live"] & (np.arange(10) != v[:, None]))
    x, j, _ = design(z)
    y, h, _ = design(rev)
    width = x["pair"].shape[1]
    X = {
        k: np.c_[x[k], y[k][:, width:]]
        for k in ("pair", "current", "wrong", "lag", "reverse", "cue", "placebo", "recent")
    }
    death = z["died"]
    ka, kv = z["killer"][u, a], z["killer"][u, v]
    ta, tv = death[u, a], death[u, v]
    both = (ta <= 128) & (tv <= 128)
    refund = both & (tv < ta) & (kv == a) & (ka >= 0) & (death[u, ka] > ta)
    punish = both & (ta < tv) & (ka == v) & (kv >= 0) & (death[u, kv] > tv)
    target = np.column_stack([refund, punish]).astype(float)
    assert rev["guard"][u[refund], ka[refund]].all()
    assert z["guard"][u[punish], kv[punish]].all()
    state = (ta <= 128).astype(int) + 2 * (tv <= 128)
    code = np.where(refund, 4, np.where(punish, 5, state))
    with np.load(OUT / "estuaryhelp-local.npz") as f:
        full = read()
        idx = full["live"][np.arange(len(full["r"])), full["j"]]
        for key in ("r", "tick"):
            np.testing.assert_array_equal(f[key][idx], z[key])
        table = f["p_coupled"][idx].sum(1).astype(float).clip(min=1e-9)
    ratio = table[:, 0] * table[:, 3] / (table[:, 1] * table[:, 2])
    pa, pv = risk[u, a], risk[u, v]
    lo, hi = np.maximum(0, pa + pv - 1), np.minimum(pa, pv)
    for _ in range(48):
        mid = (lo + hi) / 2
        small = mid * (1 - pa - pv + mid) < ratio * (pa - mid) * (pv - mid)
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    fate = np.column_stack([1 - pa - pv + lo, pa - lo, pv - lo, lo])
    np.testing.assert_allclose(fate.sum(1), 1)
    assert fate.min() >= -1e-7
    return X, target, pa * pv, fate, code, np.c_[h["current"], j["current"]]


def survival(z, risk):
    n = len(risk)
    alive = z["live"].copy()
    for role in ("i", "j"):
        alive[np.arange(n), z[role]] = False
    died = alive & (z["died"] <= 128)
    obs = died[:, :5].sum(1) - died[:, 5:].sum(1)
    prob = np.ones((n, 1))
    for t in range(10):
        p = (risk[:, t] * alive[:, t])[:, None]
        if t >= 5:
            p = 1 - p
        prob = np.c_[prob * (1 - p), np.zeros(n)] + np.c_[np.zeros(n), prob * p]
    np.testing.assert_allclose(prob.sum(1), 1)
    return obs, prob


def run(d, z, X, Y, ind, fate, code, risk, bank, prior):
    n = len(Y)
    both = code >= 3
    sided = np.where(z["i"] < 5, 1.0, -1.0)
    target = d.win.to_numpy(float)[z["r"]]
    obs, pmf = survival(z, risk)
    pred = {k: np.zeros_like(Y) for k in X}
    direct = np.zeros_like(Y)
    gate = np.zeros_like(Y)
    dual = np.zeros(n)
    flat = {k: np.zeros_like(Y) for k in ("pair", "wrong", "lag", "cue", "placebo")}
    chain = np.zeros_like(Y)
    a, v = z["i"], z["j"]
    u = np.arange(n)
    ka, kv = z["killer"][u, a], z["killer"][u, v]
    ta, tv = z["died"][u, a], z["died"][u, v]
    opening = np.c_[(tv <= 128) & (kv == a) & (tv < ta), (ta <= 128) & (ka == v) & (ta < tv)]
    assert (opening >= Y).all()
    win = {k: np.zeros(n) for k in ("direct", "fate", "trade", "count", "branch", "swap", "old", "sound")}
    frame = d.iloc[z["r"]]
    teams = frame.pair.str.split("|", regex=False)
    for tr, te, eta in zip(*bank, strict=True):
        if not te.any():
            continue
        assert set(teams[tr].explode()).isdisjoint(teams[te].explode())
        for field in ("event", "map"):
            assert set(frame[field][tr]).isdisjoint(frame[field][te])
        cond = tr & both
        for k, x in X.items():
            p = logistic(x[cond], Y[cond], x[te])
            pred[k][te] = p / np.maximum(1, p.sum(1, keepdims=True))
        x = X["current"]
        for name, arr in flat.items():
            v0 = X[name]
            prob = logistic(v0[tr], Y[tr], v0[te])
            arr[te] = prob / np.maximum(1, prob.sum(1, keepdims=True))
        targets = np.c_[Y, Y.sum(1), both, opening]
        p = logistic(x[tr], targets[tr], x[te])
        direct[te] = p[:, :2] / np.maximum(1, p[:, :2].sum(1, keepdims=True))
        dual[te] = p[:, 3]
        pfirst = p[:, 4:] / np.maximum(1, p[:, 4:].sum(1, keepdims=True))
        exclusive = np.zeros_like(pfirst)
        for side in range(2):
            cases = tr & opening[:, side]
            chain[te, side] = pfirst[:, side] * logistic(x[cases], Y[cases, side, None], x[te]).ravel()
            lone = tr & (code == 2 - side)
            exclusive[:, side] = (
                fate[te, 2 - side] * logistic(x[lone], opening[lone, side, None].astype(float), x[te]).ravel()
            )
        cases = tr & (code >= 4)
        order = logistic(x[cases], Y[cases, :1], x[te])
        gate[te] = p[:, 2, None] * np.c_[order, 1 - order]
        base = intercept(np.c_[eta, 0.20 * standard(x, tr)])
        for name in ("origin", "chain_plain", "chain_value"):
            if name == "origin":
                # Columns: only A dies, only V dies, dual without trade, two trades,
                # then only V or only A dies to the other focal player.
                scenario = code.copy()
                prob = np.c_[fate[te], pred["current"][te] * fate[te, 3, None], exclusive]
                prob[:, 3] -= prob[:, 4:6].sum(1)
                prob[:, 1:3] -= exclusive[:, ::-1]
                M = (
                    np.array(
                        [
                            [0, 0, 0, 0, 0, 0, 0],
                            [1, 0, 0, 0, 0, 0, 0],
                            [0, 1, 0, 0, 0, 0, 0],
                            [1, 1, 1, 0, 0, 0, 0],
                            [1, 1, 1, 1, 0, 0, 0],
                            [1, 1, 1, 0, 1, 0, 0],
                            [0, 1, 0, 0, 0, 1, 0],
                            [1, 0, 0, 0, 0, 0, 1],
                        ],
                        float,
                    )
                    * 2
                )
                for s in (0, 1):
                    scenario[(code == 2 - s) & opening[:, s]] = 6 + s
            else:
                scenario = opening.astype(int) @ np.array([1, 2])
                prob = np.c_[1 - pfirst.sum(1), pfirst]
                M = np.array([[0, 0], [1, 0], [0, 1]], float) * 2
                if name == "chain_value":
                    scenario += 2 * (code >= 4)
                    prob = np.c_[prob, chain[te]]
                    prob[:, 1:3] -= chain[te]
                    M = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]], float) * 2
            assert prob.min() > -1e-7 and np.max(abs(prob.sum(1) - 1)) < 1e-6
            matrix = np.c_[base, M[scenario] * sided[:, None], M[scenario] * 0.4, obs * 2]
            coef = fit(matrix[tr], target[tr], 155, eta[tr])
            b = base.shape[1]
            k = M.shape[1]
            scores = (
                (eta[te] + base[te] @ coef[:b])[:, None]
                + sided[te, None] * (M @ coef[b : b + k])
                + 0.4 * (M @ coef[b + k : b + 2 * k])
            )
            values = (expit(scores[:, :, None] + 2 * coef[-1] * np.arange(-5, 6)) * pmf[te, None, :]).sum(2)
            win.setdefault(name, np.empty(n))[te] = (values * prob).sum(1)
        for name, extra, split in [
            ("direct", False, False),
            ("fate", False, False),
            ("trade", False, True),
            ("count", True, False),
            ("branch", True, True),
        ]:
            # Code 3 is dual death without a recognized trade, 4 and 5 are the two orderings.
            states = np.array(
                [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 0, 1]],
                float,
            )
            M = states[:, : 5 if split else 3] * 2
            if name == "direct":
                M = M[:, :0]
            addon = np.c_[M[code] * sided[:, None], M[code] * 0.4]
            if extra:
                addon = np.c_[addon, obs * 2]
            design = np.c_[base, addon]
            coef = fit(design[tr], target[tr], 155, eta[tr])
            b = base.shape[1]
            logits = eta[te] + base[te] @ coef[:b]
            k = M.shape[1]
            scores = logits[:, None] + sided[te, None] * (M @ coef[b : b + k]) + 0.4 * (M @ coef[b + k : b + 2 * k])
            if extra:
                values = (expit(scores[:, :, None] + 2 * coef[-1] * np.arange(-5, 6)) * pmf[te, None, :]).sum(2)
            else:
                values = expit(scores)
            estimate = (fate[te] * values[:, :4]).sum(1)
            if split:
                effect = fate[te, 3, None] * (values[:, 4:] - values[:, 3, None])
                choices = {name: "current"}
                if extra:
                    choices.update(swap="wrong", old="lag", sound="cue")
                for out, head in choices.items():
                    win[out][te] = estimate + (pred[head][te] * effect).sum(1)
            else:
                win[name][te] = estimate
    pred.update({"flat_" + k: v for k, v in flat.items()})
    pred.update(
        chain=chain, gate=gate, hybrid=(gate + direct) * 0.5, direct=direct, independent=pred["current"] * ind[:, None]
    )
    win["previous"] = prior["previous"]
    return pred, win, target, dual


def summary(d, z, Y, ind, fate, code, chosen, pred, win, target, dual):
    rows = []
    r, t = z["r"], z["tick"]
    full = np.arange(len(r))
    early = first(r >= 0, r, t)
    both = code >= 3

    def record(label, group, sel, base, name, y, a, b):
        frame = d.iloc[r[sel]].reset_index(drop=True)
        w = weights(frame)
        truth = y[sel].astype(float)
        before = (a[sel] - truth) ** 2
        after = (b[sel] - truth) ** 2
        ci = compare(frame, before - after, w)
        rows.append(
            dict(
                label=label,
                group=group,
                base=base,
                model=name,
                n=len(sel),
                events=int(truth.sum()),
                rate=w @ truth,
                mean=w @ b[sel],
                start=w @ before,
                brier=w @ after,
                gain=w @ (before - after),
                low=ci["series_low"],
                high=ci["series_high"],
                series=ci["series_n"],
                up=ci["series_up"],
            )
        )

    for group, sel in [("all", full), ("first", early)]:
        record("both", group, sel, "independent", "transport", both, ind, fate[:, 3])
        record("both", group, sel, "direct", "transport", both, dual, fate[:, 3])
        for k, b in win.items():
            if k == "direct":
                continue
            ref = "direct" if k in ("count", "fate") else ("fate" if k == "trade" else "count")
            record("T_win", group, sel, ref, k, target, win[ref], b)
        record("T_win", group, sel, "chain_plain", "chain_value", target, win["chain_plain"], win["chain_value"])
        record("T_win", group, sel, "branch", "origin", target, win["branch"], win["origin"])
        record("T_win", group, sel, "previous", "branch", target, win["previous"], win["branch"])
    for c, label in enumerate(["refund", "punish", "either"]):

        def col(y, c=c):
            return y[:, c] if c < 2 else y.sum(1)

        y = col(Y)
        p = {
            key: col(value)
            * (
                fate[:, 3]
                if not key.startswith("flat_") and key not in ("direct", "independent", "gate", "hybrid", "chain")
                else 1
            )
            for key, value in pred.items()
        }
        for k in ("direct", "independent", "pair", "wrong", "lag", "reverse", "cue", "placebo", "recent"):
            ref = "current" if k in ("cue", "recent") else ("cue" if k == "placebo" else k)
            alt = k if ref == "current" else "current" if k != "placebo" else k
            record(label, "all", full, ref, alt, y, p[ref], p[alt])
            if k not in ("direct", "independent"):
                record(label, "dual_only", full[both], ref, alt, y, col(pred[ref]), col(pred[alt]))
        record(label, "first", early, "direct", "current", y, p["direct"], p["current"])
        if c == 2:
            record(label, "all", full, "gate", "chain", y, p["gate"], p["chain"])
        for k in ("gate", "hybrid", "chain"):
            for group, sel in (("all", full), ("first", early)):
                record(label, group, sel, "direct", k, y, p["direct"], p[k])
        for k in ("pair", "wrong", "lag", "cue", "placebo"):
            alt = "flat_" + k
            ref = "direct" if k != "placebo" else "flat_cue"
            record(label, "all", full, alt, ref, y, p[alt], p[ref])
        if c == 2:
            for signal in ("direct", "gate", "chain"):
                for cutoff in (0.2, 0.3, 0.4):
                    ids = first(p[signal] >= cutoff, r, t)
                    u = np.arange(len(r))
                    which = (pred[signal][:, 1] > pred[signal][:, 0]).astype(int)
                    slot = np.where(which, z["j"], z["i"])
                    correct = Y[u, which] > 0
                    named = correct & (chosen[u, which] == z["killer"][u, slot])
                    lead = z["died"][u, slot] >= 32
                    rows.append(
                        dict(
                            label=label,
                            group="alert",
                            model=signal,
                            threshold=cutoff,
                            n=len(ids),
                            events=int(y[ids].sum()),
                            rate=y[ids].mean(),
                            mean=p[signal][ids].mean(),
                            named=named[ids].sum(),
                            lead32=(correct & lead)[ids].sum(),
                            direction=correct[ids].sum(),
                            named32=(named & lead)[ids].sum(),
                        )
                    )
            continue
        u = np.arange(len(r))
        actor = z["i"] if c == 0 else z["j"]
        ok = (z["killer"][u, actor] == chosen[:, c]) & (y > 0)
        for signal in ("current", "direct", "gate", "chain"):
            for cutoff in (0.10, 0.20, 0.30):
                sel = first(p[signal] >= cutoff, r, t)
                if not len(sel):
                    continue
                rows.append(
                    dict(
                        label=label,
                        group="alert",
                        model=signal,
                        threshold=cutoff,
                        n=len(sel),
                        events=int(y[sel].sum()),
                        rate=y[sel].mean(),
                        mean=p[signal][sel].mean(),
                        named=ok[sel].sum(),
                        named32=(ok[sel] & (z["died"][sel, actor[sel]] >= 32)).sum(),
                        lead32=((y[sel] > 0) & (z["died"][sel, actor[sel]] >= 32)).sum(),
                    )
                )
                if cutoff == 0.10 and signal in ("current", "chain"):
                    for hit in (True, False):
                        ids = sel[(ok[sel] if hit else y[sel] == 0)]
                        if len(ids):
                            m = ids[p[signal][ids].argmax()]
                            print(
                                label,
                                signal,
                                hit,
                                d.iloc[r[m]][["series", "demo", "map", "round"]].to_dict(),
                                t[m],
                                z["i"][m],
                                z["j"][m],
                                chosen[m, c],
                                z["died"][m, [z["i"][m], z["j"][m]]],
                                p[signal][m],
                                target[m],
                                flush=True,
                            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "marshcover.csv", index=False, float_format="%.9f")
    print(
        out[(out.group == "all") & (out.model.isin(["branch", "transport", "current", "cue"]))][
            ["label", "base", "model", "events", "start", "brier", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d = development()[0]
    z, bank, risk, prior = data()
    X, Y, ind, fate, code, chosen = setup(z, risk)
    print("states", np.bincount(code), flush=True)
    pred, win, target, dual = run(d, z, X, Y, ind, fate, code, risk, bank, prior)
    summary(d, z, Y, ind, fate, code, chosen, pred, win, target, dual)


if __name__ == "__main__":
    main()
