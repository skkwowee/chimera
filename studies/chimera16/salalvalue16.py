"""Salal. Is team inventory forecasting an earlier plant or outright resolution?

Repeat Redbud Stock on fixed development folds. Primary winner contrast
fixed before fitting: strict equal-pause Tree versus Sumac Average. At
each pause restore the existing Yarn 15s joint forecast to Sumac's
marginal victory chance, preserving resolution probabilities. Apply
three log-odds innovations in sequence to forecast the following.
* A plant by 15 seconds.
* Conditional on no such plant, either side winning by 15 seconds.
* Conditional on such an early win without planting, a T win.
Integrate all branches at the pause. Keep the existing conditional T
victory chances after a plant and for continuing rounds. Training-only
subsets identify conditional events. A plant always takes precedence
over a subsequent end. Others are labeled even when the round is short.

Fit four unweighted binary heads (including a direct T-win control) in
each outer training set using Redbud's roster, C4 timing and actions,
travel, projected threat and proximity controls. Add a single profiled
Newton step for aggregate inventory (ridge 625), allowing nuisance
coefficients to adjust with ridge 100. Transfer only the shift in log
odds limited to +/-0.10 to the frozen held forecast. No fitted forecasts
enter estimation. Team inventory includes weapons, utility, CT kits,
recent fire-grenade throws and active burns. Two-second stale inventory
retains current survivors and heat. Dry omits heat. Heat omits inventory.
Plant_only retains the current no-plant mix. Finish_only retains plant
chance. Direct adjusts aggregate T-win odds inside the existing bounds.

Secondary after the primary test: Balanced restores Sumac's marginal
T win without altering the new conditional law given the winner. Joint6
and Resolution4 sum squared errors over the six states (continuing and
planted with each possible winner, CT end, T end) and four outcomes
(continuing, planted, CT end, T end). Branch and Within decompose the
Tree gain for win. Branch substitutes the held conditional T-win price
of the observed outcome as the scoring target. Within captures the rest,
twice the T-win prediction shift times actual win minus that price. This
is an accounting diagnostic only. No future labels in the updates.

Strict excludes both clubs, event and map. Teams, maps and extra reuse
Oakgrid training and held masks to match all existing forecasts. See
Islegrid and Volleyfirst for exact exclusions. These are overlapping development
panels, not independent replications. Redbud Stock was selected in
strict after comparing controls. Review weights series, round and pause
equally in succession. Fixed-prediction intervals resample series and
omit selection and fitting uncertainty. Gains are Brier reductions.
This tests forecasting, not information available to actual players.
"""

import numpy as np
import pandas as pd
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from jarrahvalue16 import logistic
from larchearly16 import LINK, WIN, joint
from order16 import weights
from redbudvalue16 import data, shift
from scipy.special import expit
from sumacbuy16 import evaluate
from tidetail16 import intervals


def setup():
    z = data(development()[0])
    r = z["r"]
    live = z["live"]
    button = load("quaygrid", r, "x")[0]
    end, y = load("passagegrid", r, "end", "y15")
    plant = np.isin(y, [1, 2])
    terminal = y >= 3
    assert not (plant & terminal).any()
    win = z["targets"]["win"]
    all_rows = np.ones(len(r), bool)
    z["heads"] = dict(
        plant=(all_rows, plant), deadline=(~plant, terminal), side=(terminal, win), direct=(all_rows, win)
    )
    z["truth"] = dict(
        win=win,
        plant15=plant.astype(float),
        end15=terminal.astype(float),
        ct15=(y == 3).astype(float),
        t15=(y == 4).astype(float),
    )
    spatial = z["diagnostic"]["spatial"]
    z["ctrl"] = np.c_[spatial, (button * z["c"][:, :, None]).sum(1), end]
    stock = z["diagnostic"]["team"][:, spatial.shape[1] :]
    assert stock.shape[1] == 15

    def items(t):
        raw = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, t].astype(float) * live[:, :, None]
        kit = np.load(OUT / "kits-local.npy", mmap_mode="r")[r, t] * live
        a = np.stack([raw[:, :, 1], raw[:, :, 4:6].sum(2), raw[:, :, 2], raw[:, :, 3], raw[:, :, 6:10].sum(2)], 2)
        return np.c_[a.reshape(len(r), 2, 5, 5).sum(2).reshape(len(r), 10), kit.sum(1)]

    np.testing.assert_array_equal(items(-1), stock[:, :11])
    z["stock"] = dict(tree=stock, stale=np.c_[items(-5), stock[:, 11:]], dry=stock[:, :11], heat=stock[:, 11:])
    return z


def refit(z, s):
    with np.load(OUT / "oakgrid-local.npz") as f:
        train, test = f[s + "_train"], f[s + "_test"]
    assert not (test & train).any() and test.sum(0).max() == 1
    if s == "strict":
        np.testing.assert_array_equal(train, z["folds"][0])
        np.testing.assert_array_equal(test, z["folds"][1])
    ix = np.flatnonzero(test.any(0))
    out = {k: {a: np.full(len(z["r"]), np.nan) for a in z["heads"]} for k in z["stock"]}
    for eligible, te in zip(train, test, strict=True):
        for name, (mask, y0) in z["heads"].items():
            tr = eligible & mask
            y = y0[tr].astype(float)
            assert 0 < y.sum() < len(y)
            x = design(z["ctrl"], tr)
            x = np.c_[np.ones(len(x)), x]
            u = x[tr]
            v = x[te]
            b = logistic(u[:, 1:], u[:, :0], y)
            p = expit(u @ b)
            fisher = p * (1 - p)
            g = u.T * fisher
            h = g @ u + np.diag(np.r_[0.0, np.full(u.shape[1] - 1, 100.0)])
            for k, stock in z["stock"].items():
                if k != "tree" and name == "direct":
                    continue
                a = design(stock, tr)
                fit = a[tr]
                cross = g @ fit
                projection = np.linalg.solve(h, cross)
                cov = (fit.T * fisher) @ fit - cross.T @ projection
                step = np.linalg.solve(cov + 625 * np.eye(fit.shape[1]), fit.T @ (y - p))
                out[k][name][te] = ((a[te] - v @ projection) @ step).clip(-0.1, 0.1)
    return ix, {k: {key: v[ix] for key, v in row.items() if key != "direct" or k == "tree"} for k, row in out.items()}


def forecast(z, s, policy, ix, bank):
    r = z["r"][ix]
    anchor = load(f"sumacblend-{s}-{policy}", r, "average")[0]
    yarn = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0]
    q = yarn @ LINK
    cond = yarn[:, [1, 3]] / q[:, :2].clip(min=1e-12)
    fixed = joint(q, cond, anchor)
    np.testing.assert_allclose(fixed @ WIN, anchor, atol=1e-7)
    plant = q[:, 1]
    assert np.all(plant < 1.0)
    end = q[:, 2:].sum(1)
    no_plant_end = end / (1 - plant)
    terminal_win = q[:, 3] / end
    prices = fixed[:, [1, 3]] / q[:, :2].clip(min=1e-12)
    assert no_plant_end.max() < 1 + 1e-9
    estimates = {k: {} for k in z["truth"]}

    def record(name, ps=0, es=0, ts=0):
        p = shift(plant, ps)
        conditional_end = shift(no_plant_end.clip(0.0, 1.0), es)
        t = shift(terminal_win, ts)
        done = (1.0 - p) * conditional_end
        cont = (1.0 - p) * (1.0 - conditional_end)
        victory = p * prices[:, 1] + cont * prices[:, 0] + done * t
        estimates["plant15"][name] = p
        estimates["end15"][name] = done
        estimates["ct15"][name] = done * (1.0 - t)
        estimates["t15"][name] = done * t
        estimates["win"][name] = victory
        np.testing.assert_allclose(cont + p + done * t + done * (1.0 - t), 1.0, atol=1e-8)
        assert np.all(victory + 1e-9 >= done * t) and np.all(victory <= 1.0 - done * (1.0 - t) + 1e-9)

    record("base")
    np.testing.assert_allclose(estimates["win"]["base"], anchor, atol=1e-7)
    estimates["win"]["base"] = anchor
    for k, changes in bank.items():
        record(k, changes["plant"], changes["deadline"], changes["side"])
    c = bank["tree"]
    record("plant_only", ps=c["plant"])
    record("finish_only", es=c["deadline"], ts=c["side"])
    record("volume", ps=c["plant"], es=c["deadline"])
    estimates["win"]["direct"] = shift(anchor, c["direct"]).clip(q[:, 3], 1.0 - q[:, 2])

    # Construct the updated six-way law, then change only its winner
    # margin back to Sumac via P(state|winner)*P(winner).
    p = estimates["plant15"]["tree"]
    ct = estimates["ct15"]["tree"]
    t = estimates["t15"]["tree"]
    cont = (1.0 - p - ct - t).clip(0.0, 1.0)
    tree = np.c_[cont * (1.0 - prices[:, 0]), cont * prices[:, 0], p * (1.0 - prices[:, 1]), p * prices[:, 1], ct, t]
    np.testing.assert_allclose(tree @ WIN, estimates["win"]["tree"], atol=1.0e-8)
    balanced = tree.copy()
    for j, mass in enumerate((1.0 - anchor, anchor)):
        cols = j == WIN
        current = tree[:, cols].sum(1)
        assert (current > 0).all()
        balanced[:, cols] *= (mass / current)[:, None]
    np.testing.assert_allclose(balanced @ WIN, anchor, rtol=0, atol=1e-10)
    np.testing.assert_allclose(balanced.sum(1), 1.0, rtol=0, atol=1e-10)
    for name, values in dict(
        plant15=balanced[:, 2:4].sum(1), end15=balanced[:, 4:].sum(1), ct15=balanced[:, 4], t15=balanced[:, 5]
    ).items():
        estimates[name]["balanced"] = values
    return estimates, dict(base=fixed, tree=tree, balanced=balanced), prices


def audit(rows, z, s, policy, ix, estimates, laws, prices):
    f = z["frame"].iloc[ix].reset_index(drop=True)
    w = weights(f) if policy == "review" else np.ones(len(f))
    w = w / w.sum()
    truth = {k: u[ix] for k, u in z["truth"].items()}
    y = truth["win"]
    state = np.where(truth["end15"] > 0, 4, 2 * truth["plant15"]) + y
    oh = np.eye(6)[state.astype(int)]
    np.testing.assert_array_equal(oh @ WIN, y)
    realized = oh @ LINK
    np.testing.assert_array_equal(realized[:, 1], truth["plant15"])
    # Retrospective decomposition at the observed branch's held price.
    # Every model was finalized above before computing these quantities.
    observed = (realized[:, :2] * prices).sum(1) + realized[:, 3]
    base = estimates["win"]["base"]
    pred = estimates["win"]["tree"]
    branch_base = (base - observed) ** 2
    branch_tree = (pred - observed) ** 2
    within = 2.0 * (pred - base) * (y - observed)
    np.testing.assert_allclose(branch_base - branch_tree + within, (base - y) ** 2 - (pred - y) ** 2, atol=1e-10)

    def save(task, ref, name, gain, a=np.nan, b=np.nan):
        ci = intervals(f, w, gain[:, None])
        rows.append(
            dict(
                split=s,
                policy=policy,
                task=task,
                scope="all",
                ref=ref,
                model=name,
                n=len(f),
                series=f.series.nunique(),
                base=a,
                score=b,
                gain=w @ gain,
                low=ci["series_low"][0],
                high=ci["series_high"][0],
                up=ci["series_up"][0],
            )
        )
        if policy == "clock":
            print(
                s,
                task,
                ref,
                name,
                "gain",
                round(w @ gain, 8),
                round(rows[-1]["low"], 8),
                round(rows[-1]["high"], 8),
                flush=True,
            )

    save("branch", "base", "tree", branch_base - branch_tree, w @ branch_base, w @ branch_tree)
    save("within", "base", "tree", within)
    for task, mat in (("joint6", np.eye(6)), ("resolution4", LINK)):
        loss = {k: np.square((v - oh) @ mat).sum(1) for k, v in laws.items()}
        for a, b in (("base", "tree"), ("base", "balanced"), ("tree", "balanced")):
            save(task, a, b, loss[a] - loss[b], w @ loss[a], w @ loss[b])


def score(rows, z, s, policy, ix, estimates):
    frame = z["frame"].iloc[ix].reset_index(drop=True)
    scopes = {"all": np.arange(len(ix))}
    if policy == "clock" and s == "strict":
        scopes.update(
            core=np.flatnonzero(z["core"][ix]),
            extra=np.flatnonzero(~z["core"][ix]),
            late=np.flatnonzero(z["left"][ix] <= 25),
        )
    for scope, a in scopes.items():
        f = frame.iloc[a].reset_index(drop=True)
        w = weights(f) if policy == "review" else np.ones(len(f))
        for task, bank in estimates.items():
            tests = [("base", "tree")]
            if task != "win" and scope == "all":
                tests.append(("base", "balanced"))
            if task in ("win", "plant15") and scope == "all":
                tests += [(k, "tree") for k in ("dry", "heat", "stale")]
            if task == "win" and scope == "all":
                tests += [("base", k) for k in ("plant_only", "direct", "finish_only")] + [
                    (k, "tree") for k in ("plant_only", "direct", "volume")
                ]
            evaluate(
                rows,
                s,
                policy,
                scope,
                f,
                z["truth"][task][ix[a]],
                {k: u[a] for k, u in bank.items()},
                tests,
                w,
                task=task,
            )
            for row in rows[-len(tests) :]:
                p = bank[row["model"]][a]
                q = bank[row["ref"]][a]
                row["rms"] = np.sqrt(np.average((p - q) ** 2, weights=w))
                if scope == "all" and row["ref"] == "base" and (policy == "clock" or task == "plant15"):
                    print(
                        s,
                        policy,
                        task,
                        row["model"],
                        *(round(row[k], 8) for k in ("base", "score", "gain", "low", "high")),
                        flush=True,
                    )


def main():
    z = setup()
    rows = []
    for s in ("strict", "teams", "maps", "extra"):
        ix, bank = refit(z, s)
        for policy in ("clock", "review"):
            scores, laws, prices = forecast(z, s, policy, ix, bank)
            audit(rows, z, s, policy, ix, scores, laws, prices)
            score(rows, z, s, policy, ix, scores)
    pd.DataFrame(rows).to_csv(OUT / "salalvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
