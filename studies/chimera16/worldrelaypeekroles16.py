"""Isolate each role's equipment signals and evaluate equal-budget spectator cuts."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekclip16 import OUT, choice, fit, inputs, inventory, models


def run():
    d, lead, s, teams, pair, y, features, i, j = inputs()
    n = len(y)
    _, bank = models(d, i, j, features["access"])
    inv = inventory(d, i, j, bank["own"])
    full = inv["full"]
    np.testing.assert_array_equal(np.delete(full, np.arange(-10, -2), 2), inv["base"])
    design = dict(
        base=inv["base"],
        attacker=np.delete(full, np.arange(-6, -2), 2),
        victim=np.delete(full, np.arange(-10, -6), 2),
        full=full,
    )
    row = np.arange(n)
    valid = y < 40
    ready = valid & (lead >= 16)
    opener = d.k.to_numpy()
    truth = np.eye(41)[y][:, :40]

    def marginal(prob, slot):
        result = np.zeros((n, 10))
        np.add.at(result, (row[:, None], slot), prob)
        return result

    atk = marginal(truth, i)
    vic = marginal(truth, j)
    involved = atk + vic
    stay = involved[row, opener] > 0
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekclip16_scores.csv")
    rows = []
    calls = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        losses = {}
        for key, z in design.items():
            joint = choice(z, y, np.ones(n), masks)[:, :40]
            cond = joint / joint.sum(1, keepdims=True)
            losses[key] = dict(
                identity=((truth - cond) ** 2).sum(1),
                attacker=((marginal(cond, i) - atk) ** 2).sum(1),
                victim=((marginal(cond, j) - vic) ** 2).sum(1),
            )
            _, beta = fit(z[row, y], ready, None, s, masks=[(tr & valid, te) for tr, te in masks], coefficients=True)
            timely = joint / (1 + np.exp(-np.einsum("npc,nc->np", z[:, :40], beta)))
            hold = (marginal(joint, i) + marginal(joint, j))[row, opener]
            alt = marginal(timely, i) + marginal(timely, j)
            alt[row, opener] = -np.inf
            cam = alt.argmax(1)
            gain = alt[row, cam] - hold
            switch = np.zeros(n, bool)
            for _, te in masks:
                ids = np.flatnonzero(te)
                switch[ids[np.argsort(-gain[ids], kind="stable")[: round(len(ids) * 0.25)]]] = True
            hit = involved[row, cam] > 0
            usable = np.where(switch, hit & ready, stay)
            losses[key]["camera_miss"] = 1 - usable.astype(float)
            calls.append(
                dict(
                    split=split,
                    model=key,
                    task="camera",
                    calls=switch.sum(),
                    hits=sum(hit & switch),
                    false=sum(switch & ~hit),
                    timely=sum(hit & ready & switch),
                    lead64=sum(hit & switch & (lead >= 64)),
                    expected=alt[row, cam][switch].sum(),
                    total_timely=usable.sum(),
                )
            )
            conf = joint.max(1)
            alert = conf >= 0.5
            exact = alert & (joint.argmax(1) == y)
            calls.append(
                dict(
                    split=split,
                    model=key,
                    task="pair",
                    calls=alert.sum(),
                    hits=exact.sum(),
                    false=sum(alert & ~exact),
                    timely=sum(exact & ready),
                    lead64=sum(exact & (lead >= 64)),
                    expected=conf[alert].sum(),
                    total_timely=sum(exact & ready),
                )
            )
        prior = old.query("split==@split and task=='identity' and model=='full' and ref=='base'").iloc[0]
        np.testing.assert_allclose(
            [losses[k]["identity"][valid].mean() for k in ["full", "base"]], [prior.brier, prior.baseline], atol=1e-7
        )
        for task in losses["base"]:
            keep = valid if task != "camera_miss" else np.ones(n, bool)
            denom = np.bincount(s, weights=keep)[draws].sum(1)
            for name, ref in [
                ("attacker", "base"),
                ("victim", "base"),
                ("full", "base"),
                ("full", "attacker"),
                ("full", "victim"),
            ]:
                err = losses[name][task]
                delta = err - losses[ref][task]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=keep.sum(),
                        loss=err[keep].mean(),
                        baseline=losses[ref][task][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    for suffix, data in [("scores", rows), ("calls", calls)]:
        df = pd.DataFrame(data)
        print(df.query("split=='series'").to_string(index=False))
        df.to_csv(OUT / f"worldrelaypeekroles16_{suffix}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
