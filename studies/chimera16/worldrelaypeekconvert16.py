"""First damage, immediate lethality and same-pair conversion after opening death."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldrelaypeeklate16 import OUT, choice, damage, history, inputs, inventory, models, projections
from worldrelaypeekrole16 import fit, marginal, states


def labels(d, i, j, hit, lead):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    result = np.zeros((len(d), 4), bool)
    for u in np.flatnonzero(hit < 40):
        row = d.iloc[u]
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, _ = log[lo:hi].T
        dt = t - row.tick
        death = (kind == 1) & (dt > 0) & (dt <= 64)
        same = death & (gun == 1) & (a == i[u, hit[u]]) & (b == j[u, hit[u]]) & (dt >= lead[u])
        if same.any():
            stamp = dt[same].min()
            result[u] = [stamp == lead[u], True, (death & (dt < stamp)).any(), sum(death & (dt == stamp)) > 1]
    return result.T


def run():
    d, _, s, teams, pair, _, features, i, j, direct = inputs(resources=True)
    n = len(d)
    k = d.k.to_numpy()
    win = d.win.to_numpy(copy=True)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    designs = projections(d, i, j, burst["count"])
    hit, lead, tied = damage(d, i, j, timing=True, horizon=32)
    lethal, converted, intervening, simultaneous = labels(d, i, j, hit, lead)
    target = j == k[:, None]
    reply = np.pad(target, ((0, 0), (0, 1)))[np.arange(n), hit]
    for subset in [hit < 40, reply]:
        print(
            "hits, lethal, converted, prior death, simultaneous",
            sum(subset),
            *[sum(subset & flag) for flag in (lethal, converted, intervening, simultaneous)],
        )
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    denom = np.bincount(s)[draws].sum(1)
    scores = []
    side = states(i, j, k, "side")
    roles = side[:, :40].argmax(2)
    expanded = np.eye(5)[np.c_[roles, roles + 2, np.zeros(n, int)]]
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        z = designs["path"]
        p = choice(z, hit, np.ones(n), masks)
        base = fit(direct, win, None, s, masks=masks)
        sidewin = (p * marginal(side, hit, direct, win, s, masks)).sum(1)
        for label, outcome in [("lethal", lethal), ("converted", converted)]:
            y = np.where(outcome, hit, 40)
            observed = np.where(hit == 40, 80, hit + 40 * outcome)
            values = marginal(expanded, observed, direct, win, s, masks)
            models_pair = dict(direct=choice(z, y, np.ones(n), masks)[:, :40])
            winners = dict(direct=base, side=sidewin)
            for key in ["path", "swap", "constant"]:
                x = designs["path" if key == "constant" else key]
                if key == "constant":
                    x = x[:, :, :1]
                _, beta = fit(
                    x[np.arange(n), hit],
                    outcome,
                    None,
                    s,
                    masks=[(tr & (hit < 40), te) for tr, te in masks],
                    coefficients=True,
                )
                q = expit(np.einsum("npf,nf->np", x[:, :40], beta))
                mass = p[:, :40] * q
                models_pair[key] = mass
                joint = np.c_[p[:, :40] - mass, mass, p[:, 40]]
                np.testing.assert_allclose(joint.sum(1), 1)
                winners[key] = (joint * values).sum(1)
            truth = np.eye(41)[y]
            losses = dict(joint={}, trade={}, winner={name: (prob - win) ** 2 for name, prob in winners.items()})
            for key, prob in models_pair.items():
                losses["joint"][key] = ((np.c_[prob, 1 - prob.sum(1)] - truth) ** 2).sum(1)
                losses["trade"][key] = ((prob * target).sum(1) - (reply & outcome)) ** 2
            for task, errs in losses.items():
                for ref, old in errs.items():
                    if ref == "path":
                        continue
                    err = errs["path"]
                    delta = err - old
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / denom
                    low, high = np.quantile(boot, [0.025, 0.975])
                    scores.append(
                        dict(
                            split=split,
                            label=label,
                            task=task,
                            ref=ref,
                            n=n,
                            hits=sum(hit < 40),
                            events=sum(outcome),
                            trades=sum(reply & outcome),
                            brier=err.mean(),
                            baseline=old.mean(),
                            delta=delta.mean(),
                            low=low,
                            high=high,
                        )
                    )
    df = pd.DataFrame(scores)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    print(df.query("split=='series'").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekconvert16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
