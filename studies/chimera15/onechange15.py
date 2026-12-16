"""One conditional distribution over ten players, with an exact team marginal."""

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from swing15 import DEST, load_forecasts, partition, weights
from synchrony15 import features
from transitions15 import targets


def fit(x, y, tr, te):
    # Scale on training windows only. Shared coefficients keep the slots exchangeable.
    scale = x[tr].std((0, 1)).clip(min=0.01)
    a = x[tr] / scale

    def objective(beta):
        score = a @ beta
        loss = logsumexp(score, axis=1) - score[np.arange(len(tr)), y[tr]]
        grad = softmax(score, axis=1)
        grad[np.arange(len(tr)), y[tr]] -= 1
        return loss.sum() + 5 * (beta @ beta), np.einsum("ij,ijk->k", grad, a) + 10 * beta

    res = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    assert res.success, res.message
    return softmax((x[te] / scale) @ res.x, axis=1)


def inputs(h, r):
    now = h[:, -1]
    side = np.broadcast_to(np.arange(10) >= 5, now.shape[:2])
    state = np.concatenate([now[:, :, [5, 6, 7, 8, 10, 11, 12]], side[..., None], r[:, -1]], axis=-1).astype(float)
    z = features(torch.tensor(h[:, :, :, :3], dtype=torch.float32), "sync0").numpy()
    move = np.concatenate([z[:, -1], z[:, -4:].mean(1), z[:, 1:].mean(1)], axis=-1)
    return state, move.astype(float)


def factor(x, label, tr, te, p, extremes):
    # A binary side model can replace the team marginal without changing any within-team odds.
    group = x.reshape(len(x), 2, 5, -1)
    team = group.mean(2)
    if extremes:
        team = np.concatenate([team, group.min(2), group.max(2)], -1)
    q = fit(team, label // 5, tr, te)
    joint = p.reshape(-1, 2, 5)
    return (q[:, :, None] * joint / joint.sum(2, keepdims=True)).reshape(-1, 10)


def main():
    from features14 import development

    dev, truth, models = load_forecasts()
    d, h, r, y = development()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    t = targets(d, h, r)[0][:, :, 1]
    eligible = (h[:, -1, :, 5] > 0).all(1) & ((t == 0).sum(1) == 1) & np.isin(y, [0, 2])
    ids = np.flatnonzero(eligible)
    label = (t[ids] == 0).argmax(1)
    np.testing.assert_array_equal(label >= 5, y[ids] == 2)
    state, move = inputs(h[ids], r[ids])
    speed = move[:, :, ::4]
    rel = np.delete(move, [0, 4, 8], axis=2)
    obs = ids < len(dev)
    frame = dev.iloc[ids[obs]]
    w = weights(frame)
    idx = np.arange(obs.sum())
    actual = label[obs]
    side = (actual >= 5).astype(int)
    print("training pool and evaluation windows", len(ids), len(idx))
    splits = []
    for fold in range(8):
        train, test = partition(d, fold)
        tr, te = [np.flatnonzero(np.isin(ids, g)) for g in (train, test)]
        assert obs[te].all() and len(tr) > 0
        splits.append((tr, te))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in splits])), idx)
    results = {}
    from candidate15 import construct

    endpoint = construct(models["candidate"])["both"][ids[obs]]
    current = endpoint[:, [0, 2]].astype(float)
    current /= current.sum(1, keepdims=True)
    p0 = np.mean(
        [
            np.load(DEST / f"{key}-players-strong.npy")[ids[obs], :, 0].astype(float)
            for key in ("permutation", "repeatpermutation")
        ],
        axis=0,
    )
    assert ((p0 > 0) & (p0 < 1)).all()
    odds = (p0 / (1 - p0)).reshape(-1, 2, 5)
    strong = odds / odds.sum(2, keepdims=True)

    def score(p):
        np.testing.assert_allclose(p.sum(1), 1)
        team = p.reshape(-1, 2, 5).sum(2)
        logp = -np.log(p[idx, actual])
        logteam = -np.log(team[idx, side])
        return dict(
            player_log=logp,
            side_log=logteam,
            within_log=logp - logteam,
            side_brier=(team[:, 1] - side) ** 2,
            player_error=(p.argmax(1) != actual).astype(float),
        )

    results["strong"] = score((current[:, :, None] * strong).reshape(-1, 10))
    results["smooth"] = score((current[:, :, None] * (0.75 * strong + 0.25 / 5)).reshape(-1, 10))
    comparisons = []
    for key in ["state", "speed", *(f"sync{i}" for i in range(5)), *(f"other{i}" for i in range(1, 5))]:
        blocks = [state]
        if key != "state":
            blocks.append(
                np.roll(speed.reshape(len(ids), 2, 5, -1), int(key[-1]), 2).reshape(speed.shape)
                if key.startswith("other")
                else speed
            )
        if key.startswith("sync"):
            rotated = np.roll(rel.reshape(len(ids), 2, 5, -1), int(key[-1]), 2).reshape(rel.shape)
            blocks.append(rotated)
        x = np.concatenate(blocks, axis=2)
        joint = np.full((len(idx), 10), np.nan)
        for marginal in (
            ["joint", "hybrid"]
            if key.startswith("other")
            else ["joint", "mean", "range"] + (["hybrid"] if key == "speed" else [])
        ):
            name = key if marginal == "joint" else key + "_" + marginal
            p = np.full((len(idx), 10), np.nan)
            for tr, te in splits:
                if marginal == "joint":
                    p[te] = fit(x, label, tr, te)
                else:
                    p[te] = factor(state if marginal == "hybrid" else x, label, tr, te, joint[te], marginal == "range")
            results[name] = score(p)
            if marginal == "hybrid" or (key == "state" and marginal == "joint"):
                conditional = p.reshape(-1, 2, 5)
                conditional = conditional / conditional.sum(2, keepdims=True)
                results[key + "_blend"] = score(
                    (current[:, :, None] * (0.75 * strong + 0.25 * conditional)).reshape(-1, 10)
                )
            if marginal == "joint":
                joint = p
            else:
                np.testing.assert_allclose(results[key]["within_log"], results[name]["within_log"], atol=1e-10)
                comparisons.append((key, name))
    np.testing.assert_allclose(results["state_mean"]["side_log"], results["speed_hybrid"]["side_log"], atol=1e-10)
    rows = []
    for metric in results["state"]:
        loss = {k: v[metric] for k, v in results.items()}
        loss["rotated_blend"] = np.mean([loss[f"other{i}_blend"] for i in range(1, 5)], 0)
        contrasts = list(comparisons) + [
            ("strong", "speed_blend"),
            ("state_blend", "speed_blend"),
            ("smooth", "speed_blend"),
            ("rotated_blend", "speed_blend"),
            ("strong", "speed_hybrid"),
        ]
        loss["reassigned"] = np.mean([loss[f"other{i}_hybrid"] for i in range(1, 5)], 0)
        contrasts.append(("reassigned", "speed_hybrid"))
        contrasts.extend([(f"other{i}_hybrid", "speed_hybrid") for i in range(1, 5)])
        contrasts.extend([("state", "speed_hybrid"), ("state_mean", "speed_hybrid")])
        for suffix in ("", "_mean", "_range"):
            loss["rotated" + suffix] = np.mean([loss[f"sync{i}" + suffix] for i in range(1, 5)], 0)
            contrasts.extend(
                [
                    (base + suffix, key + suffix)
                    for base, key in [("state", "speed"), ("speed", "sync0"), ("rotated", "sync0"), ("state", "sync0")]
                ]
            )
        for base, key in contrasts:
            if (metric == "within_log" and (base, key) in comparisons) or np.allclose(
                loss[base], loss[key], rtol=0, atol=1e-10
            ):
                continue
            by = pd.Series(w * (loss[base] - loss[key])).groupby(frame.series.to_numpy()).sum().to_numpy()
            assert len(by) == 16
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    metric=metric,
                    windows=len(idx),
                    control=base,
                    recipe=key,
                    reference=w @ loss[base],
                    value=w @ loss[key],
                    gain=by.sum(),
                    lower=lo,
                    upper=hi,
                    improved=(by > 1e-12).sum(),
                    omit_min=(by.sum() - by.max()) * 16 / 15,
                    omit_max=(by.sum() - by.min()) * 16 / 15,
                )
            )
    table = pd.DataFrame(rows)
    print(table[table.metric == "side_brier"].round(6).to_string(index=False))
    table.to_csv(DEST / "onechange.csv", index=False)


if __name__ == "__main__":
    main()
