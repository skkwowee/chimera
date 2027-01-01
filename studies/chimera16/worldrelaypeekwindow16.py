"""Separate timing and directed identity for first damage through two seconds."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekbrake16 import history_frames
from worldrelaypeeklate16 import OUT, choice, compete, damage, history, inputs, inventory, models, projections


def evaluate(p, late):
    event = late < 40
    mass = p.sum(1)
    assert ((mass > 0) & (mass < 1)).all()
    cond = p / mass[:, None]
    truth = np.eye(41)[late]
    full = np.c_[p, 1 - mass]
    joint = ((full - truth) ** 2).sum(1)
    pair = ((cond - truth[:, :40]) ** 2).sum(1)
    event_log = -np.log(np.where(event, mass, 1 - mass))
    pair_log = -np.log(np.where(event, (cond * truth[:, :40]).sum(1), 1))
    log = -np.log((full * truth).sum(1))
    np.testing.assert_allclose(log, event_log + pair_log)
    return dict(joint=joint, event=(mass - event) ** 2, pair=pair, log=log, event_log=event_log, pair_log=pair_log)


def run():
    d, _, s, teams, pair, _, features, i, j, _ = inputs(resources=True)
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    designs = projections(d, i, j, burst["count"])
    left = history_frames(d)[1]
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklate16_scores.csv")
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    scores = []
    calls = []
    for start, end in [(16, 32), (33, 64), (65, 128)]:
        hit, lead, tied = damage(d, i, j, timing=True, horizon=end)
        late = np.where(lead >= start, hit, 40)
        assert (lead <= left).all()
        print(start, end, "unique, ties through end, short rounds", sum(late < 40), sum(tied), sum(left < end))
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
            pools = choice(z, hit, np.ones(n), masks)[:, :40]
            predictions = dict(direct=choice(z, late, np.ones(n), masks)[:, :40])
            for key in ["path", "base", "swap"]:
                predictions[key] = compete(designs[key], hit, lead, late, masks, start=start)
            predictions["pooled"] = predictions["path"].sum(1, keepdims=True) * (pools / pools.sum(1, keepdims=True))
            losses = {}
            for name, p in predictions.items():
                losses[name] = evaluate(p, late)
                prob = p.max(1)
                picked = p.argmax(1)
                for budget in [50, 175]:
                    ids = np.argsort(-prob, kind="stable")[:budget]
                    ok = ids[picked[ids] == late[ids]]
                    calls.append(
                        dict(
                            start=start,
                            end=end,
                            split=split,
                            model=name,
                            budget=budget,
                            timely=len(ok),
                            false=budget - len(ok),
                            precision=len(ok) / budget,
                            recall=len(ok) / sum(late < 40),
                            mean_prob=prob[ids].mean(),
                            median_ms=np.median(lead[ok]) * 1000 / 64 if len(ok) else np.nan,
                        )
                    )
            if start == 16:
                old = prior.query("split==@split and model=='path' and ref=='direct'").iloc[0]
                np.testing.assert_allclose(
                    [losses[k]["joint"].mean() for k in ["path", "direct"]], [old.brier, old.baseline], atol=1e-7
                )
            for model, ref in [("path", "direct"), ("path", "base"), ("path", "swap"), ("pooled", "path")]:
                for task, err in losses[model].items():
                    keep = late < 40 if task == "pair" else np.ones(n, bool)
                    baseline = losses[ref][task]
                    delta = err - baseline
                    boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / np.bincount(s, weights=keep)[draws].sum(
                        1
                    )
                    low, high = np.quantile(boot, [0.025, 0.975])
                    scores.append(
                        dict(
                            start=start,
                            end=end,
                            split=split,
                            model=model,
                            ref=ref,
                            task=task,
                            n=sum(keep),
                            unique=sum(late < 40),
                            short_rounds=sum(left < end),
                            loss=err[keep].mean(),
                            baseline=baseline[keep].mean(),
                            delta=delta[keep].mean(),
                            low=low,
                            high=high,
                        )
                    )
    for key, df in [("calls", pd.DataFrame(calls)), ("scores", pd.DataFrame(scores))]:
        df.to_csv(OUT / f"worldrelaypeekwindow16_{key}.csv", index=False, float_format="%.8f")
    print(df.query("split=='series' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    run()
