"""Why does a better forecast of the next casualty fail to predict early wins?

Earliest sampled death within a round, not necessarily the first death.
Nine survivors identify a genuine opening. All held predictions are made
at the end of that death tick. Compact probability changes telescope from
direct to no casualty to equal sides to predicted side to named victim.
Side gain further splits into a step toward the realized scenario value
and a residual against final wins. That split uses future labels for
explanation only. Neither term is itself a forecast or causal attribution.

Remedy: the direct win estimate may already price expected casualties.
Estimate a roster-only prior over reply roles inside each training fold.
Start at the direct estimate and add the difference between scenario
averages under the cue forecast and this prior. Also test just the
directional innovation, using uniform victim weights within each side.
The exploratory inverse-roster mix discounts a one-player scenario
change by 2 / total survivors. The small-side gate was motivated by
inspecting these same development strata, so is descriptive only.
For the overlap comparison, weight each row by its counterpart group
frequency in the same T/CT survivor counts, opening side and phase.
Each common stratum then has identical mass in both samples. This
comparison excludes 5v4, which occurs only in first samples. Contrasts
report later minus first. Bootstrap holds overlap weights fixed.
Development only. All grouped intervals resample whole series.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate
from gapcornerval16 import scenarios, values
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def refit(d, n, r, x, y, q, roles, allowed, split):
    use = (r >= n) == (split == "extra")
    val = np.full(x.shape[:2], np.nan)
    prior = np.full((len(r), 5), np.nan)
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        a, b = np.isin(r, tr), np.isin(r, te)
        if not b.any():
            continue
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        assert np.isnan(val[b]).all()
        val[b] = values(x, y, q, a, b)
        fit = a & allowed[:, 1]
        scale = StandardScaler().fit(x[fit, 0])
        model = LogisticRegression(C=0.03, max_iter=500).fit(scale.transform(x[fit, 0]), roles[fit])
        assert model.n_iter_.max() < 500
        np.testing.assert_array_equal(model.classes_, np.arange(5))
        p = model.predict_proba(scale.transform(x[b, 0])) * allowed[b]
        prior[b] = p / p.sum(1, keepdims=True)
    for z in (val, prior):
        np.testing.assert_array_equal(np.isfinite(z).all(1), use)
    return val[use], prior[use]


def sides(role, killer):
    t_dies = np.where(killer < 5, role[:, 3:].sum(1), role[:, 1:3].sum(1))
    return np.c_[role[:, 0], t_dies, 1 - role[:, 0] - t_dies]


def diagnostic(idx, t, split, v, prior, live, y):
    k = np.arange(len(idx))
    killer = t["killer"][idx]
    q = t["second_victim"][idx] + 1
    with (
        np.load(OUT / f"gapcornercheck-{split}-local.npz") as old,
        np.load(OUT / f"gapcornerfit-{split}-local.npz") as fit,
    ):
        np.testing.assert_array_equal(old["r"], idx)
        np.testing.assert_array_equal(fit["r"], idx)
        p = aggregate(idx, fit["e"], fit["b"], fit["cues"], 10)
        role = aggregate(idx, fit["e"], fit["case"], fit["cues"], 4)
        pred = {
            key: old[key]
            for key in ("simple", "compact_none", "compact_neutral", "compact_same_side", "compact_actual")
        }
    with np.load(OUT / f"gapfresh-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], idx)
        walls = z["walls"]
    np.testing.assert_allclose(pred["compact_actual"], (p * v).sum(1))
    count = live.reshape(-1, 2, 5).sum(2)
    mean = (v[:, 1:] * live).reshape(-1, 2, 5).sum(2) / count.clip(min=1)
    event = np.c_[v[:, 0], mean]
    actual = np.eye(5)[t["reply"][idx]]
    team = sides(role, killer)
    outcome = sides(actual, killer)
    baseline = sides(prior, killer)
    np.testing.assert_allclose(team[:, 1:], p[:, 1:].reshape(-1, 2, 5).sum(2), atol=1e-10)
    np.testing.assert_allclose(pred["compact_same_side"], (event * team).sum(1))
    neutral = np.c_[team[:, 0], (1 - team[:, 0]) / 2, (1 - team[:, 0]) / 2]
    np.testing.assert_allclose(pred["compact_neutral"], (event * neutral).sum(1))
    side_diff = team[:, 2] - team[:, 1]
    prior_diff = baseline[:, 2] - baseline[:, 1]
    observed = outcome[:, 2] - outcome[:, 1]
    spread = (mean[:, 1] - mean[:, 0]) / 2
    move = pred["compact_same_side"] - pred["compact_neutral"]
    np.testing.assert_allclose(move, spread * side_diff, atol=1e-10)
    # Trade removes the known killer. Other victim roles are uniform over
    # eligible teammates or opponents, independent of future identities.
    us = live & (np.arange(10)[None, :] // 5 == killer[:, None] // 5)
    mates = us & (np.arange(10)[None, :] != killer[:, None])
    other = live & ~us

    def average(mask):
        return (mask * v[:, 1:]).sum(1) / mask.sum(1).clip(min=1)

    by_role = np.c_[v[:, 0], average(other), average(other), v[k, killer + 1], average(mates)]
    direct = pred["simple"]
    pred["center_side"] = (direct + spread * (side_diff - prior_diff)).clip(0, 1)
    pred["center_role"] = (direct + ((role - prior) * by_role).sum(1)).clip(0, 1)
    pred["direction"] = (direct + move).clip(0, 1)
    pred["half_side"] = (direct + 0.5 * spread * (side_diff - prior_diff)).clip(0, 1)
    pred["center_walls"] = (direct + ((walls - prior) * by_role).sum(1)).clip(0, 1)
    share = np.minimum(1, 2 / count.sum(1).clip(min=1))
    pred["inverse"] = direct + share * (pred["compact_actual"] - direct)
    pred["small"] = np.where((count.min(1) <= 2) & (count.min(1) > 0), pred["compact_actual"], direct)
    np.savez_compressed(OUT / f"gapopenrisk-{split}-local.npz", r=idx, prior=prior, **pred)
    loss = {k: (z - y) ** 2 for k, z in pred.items()}

    def brier(p, target):
        return ((p - target) ** 2).sum(1)

    def gain(key, ref="simple"):
        return loss[ref] - loss[key]

    realized = (event * outcome).sum(1)
    step = 2 * move * (realized - pred["compact_neutral"]) - move**2
    residual = 2 * move * (y - realized)
    np.testing.assert_allclose(step + residual, gain("compact_same_side", "compact_neutral"), atol=1e-12)
    # Future scenario scores here measure predictive headroom only.
    metrics = dict(
        compact_vs_direct=gain("compact_actual"),
        drift=gain("compact_none"),
        rate=gain("compact_neutral", "compact_none"),
        side=gain("compact_same_side", "compact_neutral"),
        identity=gain("compact_actual", "compact_same_side"),
        side_step=step,
        side_residual=residual,
        realized_vs_simple=loss["simple"] - (v[k, q] - y) ** 2,
        inverse=gain("inverse"),
        small=gain("small"),
        inverse_vs_compact=gain("inverse", "compact_actual"),
        small_vs_compact=gain("small", "compact_actual"),
        center_side=gain("center_side"),
        half_side=gain("half_side"),
        direction=gain("direction"),
        center_role=gain("center_role"),
        center_walls=gain("center_walls"),
        center_vs_compact=gain("center_side", "compact_actual"),
        role_vs_prior=brier(prior, actual) - brier(role, actual),
        role_vs_walls=brier(walls, actual) - brier(role, actual),
        next_side_vs_prior=brier(baseline, outcome) - brier(team, outcome),
        next_side_vs_fair=brier(neutral, outcome) - brier(team, outcome),
    )
    np.testing.assert_allclose(
        sum(metrics[key] for key in ("drift", "rate", "side", "identity")), metrics["compact_vs_direct"], atol=1e-12
    )
    stats = dict(
        mean_t_win=y,
        mean_simple=direct,
        mean_compact=pred["compact_actual"],
        mean_winner_opener=(killer < 5) * y + (killer >= 5) * (1 - y),
        simple_brier=loss["simple"],
        cue_role_brier=brier(role, actual),
        reply_pred=1 - role[:, 0],
        reply_actual=1 - actual[:, 0],
        correct_direction=(observed * side_diff > 0),
        wrong_direction=(observed * side_diff < 0),
        abs_direction=np.abs(side_diff),
        abs_move=np.abs(move),
        scenario_gap=np.where(count.min(1) > 0, 2 * spread, 0),
        actual_opener_side_edge=observed * (1 - 2 * (killer // 5)),
        pred_opener_side_edge=side_diff * (1 - 2 * (killer // 5)),
    )
    return metrics, stats


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["first_tick"] > 0)
    y = d.win.to_numpy()[r]
    q = t["second_victim"][r] + 1
    feature, live = scenarios(r)
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        phase = z["x"][:, -1, :, 13].max(1)
    tick = d.seconds.to_numpy()[r] * 64 + t["first_tick"][r]
    rd = d.iloc[r].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    earliest = np.full(rd.max() + 1, np.inf)
    np.minimum.at(earliest, rd, tick)
    first = earliest[rd] == tick
    assert first.sum() == len(earliest)
    clock = tick / 64
    side = t["killer"][r] // 5
    ctx = np.c_[clock, phase, clock * phase, side]
    x = np.concatenate([np.broadcast_to(ctx[:, None], (len(q), 11, 4)), feature], axis=2)
    count = live.reshape(-1, 2, 5).sum(2)
    total = count.sum(1)
    assert not ((total == 9) & ~first).any()
    advantage = (count[:, 0] - count[:, 1]) * (1 - 2 * side)
    ally = count[np.arange(len(q)), side] > 1
    active = count.min(1) > 0
    allowed = np.c_[np.ones(len(q), bool), active, active & ally, active, active & ally]
    assert allowed[np.arange(len(q)), t["reply"][r]].all()
    small = (count.min(1) <= 2) & active
    scopes = dict(
        first_large=first & ~small & active,
        later_large=~first & ~small & active,
        first_small=first & small,
        later_small=~first & small,
        later_small_even=~first & small & (advantage == 0),
        later_small_uneven=~first & small & (advantage != 0),
        later_large_even=~first & ~small & (advantage == 0),
        one_one=(total == 2) & active,
        two_two=(total == 4) & (advantage == 0),
        three_three=(total == 6) & (advantage == 0),
        four_four=(total == 8) & (advantage == 0),
        active=active,
        all_except_small_even=~(small & (advantage == 0)),
        all=first | ~first,
        first=first,
        later=~first,
        five_four=total == 9,
        five_four_t=(total == 9) & (side == 0),
        five_four_ct=(total == 9) & (side == 1),
        first_depleted=first & (total < 9),
        first_pre=first & (phase == 0),
        first_post=first & (phase == 1),
        first_even=first & (advantage == 0),
        first_ahead=first & (advantage > 0),
        first_behind=first & (advantage < 0),
        later_even=~first & (advantage == 0),
        later_ahead=~first & (advantage > 0),
        later_behind=~first & (advantage < 0),
        later_pre=~first & (phase == 0),
        later_post=~first & (phase == 1),
    )
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        idx = r[test]
        val, prior = refit(d, n, r, x, y, q, t["reply"][r], allowed, split)
        metrics, stats = diagnostic(idx, t, split, val, prior, live[test], y[test])
        names = list(metrics)
        matrix = np.column_stack(list(metrics.values()))
        g = pd.factorize(d.series.iloc[idx])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
        bands = (24 * count[:, 0] + 4 * count[:, 1] + 2 * side + phase).astype(int)[test]
        order = first[test]
        all_count = np.bincount(bands)
        chance = np.bincount(bands, weights=order, minlength=len(all_count))[bands] / all_count[bands]
        overlap = np.where(order, 1 - chance, chance) * active[test]
        np.testing.assert_allclose(np.bincount(bands, overlap * order), np.bincount(bands, overlap * ~order))
        weights = {name: mask[test].astype(float) for name, mask in scopes.items()}
        weights.update(first_overlap=overlap * order, later_overlap=overlap * ~order)
        contrasts = {"later_minus_first": ("later", "first"), "overlap_difference": ("later_overlap", "first_overlap")}
        samples = {}
        means = {}
        for name, wt in weights.items():
            use = wt > 0
            totals = np.zeros((m, len(names)))
            np.add.at(totals, g, matrix * wt[:, None])
            den = w @ np.bincount(g, wt, minlength=m)
            ok = den > 0
            samples[name] = (w[ok] @ totals) / den[ok, None]
            means[name] = totals.sum(0) / wt.sum()
            record = dict(
                split=split,
                scope=name,
                n=int(use.sum()),
                weight=wt.sum(),
                series=len(np.unique(g[use])),
                **{k: np.average(v, weights=wt) for k, v in stats.items()},
            )
            lo, hi = np.quantile(samples[name], [0.025, 0.975], axis=0)
            for j, key in enumerate(names):
                record.update({key: means[name][j], key + "_low": lo[j], key + "_high": hi[j]})
            rows.append(record)
            if name not in ("first", "later", "first_overlap", "later_overlap"):
                del samples[name]
        for name, (left, right) in contrasts.items():
            use = (weights[left] + weights[right]) > 0
            assert len(samples[left]) == len(samples[right]) == len(w)
            record = dict(split=split, scope=name, n=int(use.sum()), series=len(np.unique(g[use])))
            lo, hi = np.quantile(samples[left] - samples[right], [0.025, 0.975], axis=0)
            for j, key in enumerate(names):
                record.update({key: means[left][j] - means[right][j], key + "_low": lo[j], key + "_high": hi[j]})
            rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapopenrisk.csv", index=False)
    print(
        table.query("scope in ['all','first','later','five_four','first_even']")[
            [
                "split",
                "scope",
                "n",
                "compact_vs_direct",
                "next_side_vs_fair",
                "side_step",
                "side_residual",
                "center_side",
                "inverse",
                "small",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
