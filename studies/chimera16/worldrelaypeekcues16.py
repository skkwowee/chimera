"""Opening-clock emissions and damage for the next gun kill and offline cuts."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekcost16 import fit
from worldrelaypeekorder16 import OUT, choice, inputs


def cues(d, i, j, z, *, emit=False):
    n = len(d)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    shot = np.zeros((n, 10))
    step = np.zeros_like(shot)
    damage = np.zeros((n, 10, 10))
    for l, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        lag = row.tick - stamp
        valid = (lag >= 0) & (lag < 64) & (a >= 0) & (a < 10)
        hurt = valid & (kind == 0) & (hp > 0) & (gun == 1) & (b >= 0) & (b < 10) & (a // 5 != b // 5)
        for target, mask in [(shot, valid & (kind == 2) & (gun == 1)), (step, valid & (kind == 3))]:
            np.maximum.at(target[l], a[mask], np.exp(-lag[mask] / 24))
        np.add.at(damage[l], (a[hurt], b[hurt]), np.exp(-lag[hurt] / 24) * hp[hurt] / 100)
    r = np.arange(n)[:, None]
    live = np.arange(10) != d.v.to_numpy()[:, None]
    peer = rotate(live)
    assert live[r, peer][live].all() and (peer[live] != np.where(live)[1]).all()

    def design(u, v, count):
        extra = [shot[r, u], shot[r, v], damage[r, u, v], damage[r, v, u], step[r, u], step[r, v]]
        return np.concatenate(
            [z[:, :, :-2], np.pad(np.stack(extra[:count], 2), ((0, 0), (0, 1), (0, 0))), z[:, :, -2:]], 2
        )

    print(
        "live shot, step, direct damage rounds",
        ((shot * live) > 0).any(1).sum(),
        ((step * live) > 0).any(1).sum(),
        (damage[r, i, j] > 0).any(1).sum(),
    )
    bank = dict(
        base=z,
        fire=design(i, j, 2),
        damage=design(i, j, 4),
        full=design(i, j, 6),
        swap=design(peer[r, i], peer[r, j], 6),
    )
    return (bank, shot, step) if emit else bank


def run():
    d, lead, s, teams, pair, y, features, i, j = inputs()
    n = len(y)
    bank = cues(d, i, j, features["access"])
    row = np.arange(n)
    opener = d.k.to_numpy()
    event = y < 40
    actor = np.where(event, i[row, y.clip(max=39)], -1)
    victim = np.where(event, j[row, y.clip(max=39)], -1)
    stay = (actor == opener) | (victim == opener)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekorder16_scores.csv")
    rows = []
    calls = []

    def involve(prob):
        score = np.zeros((n, 10))
        for slot in [i, j]:
            np.add.at(score, (row[:, None], slot), prob)
        return score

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
        for name, z in bank.items():
            prob = choice(z, y, np.ones(n), masks)
            joint = prob[:, :40]
            p = joint.sum(1)
            truth = np.eye(41)[y]
            side = i // 5 == opener[:, None] // 5
            losses[name] = dict(
                joint=((prob - truth) ** 2).sum(1),
                event=(p - event) ** 2,
                identity=((joint / p[:, None] - truth[:, :40]) ** 2).sum(1),
                side=((joint * side).sum(1) / p - (actor // 5 == opener // 5)) ** 2,
            )
            if name not in ["base", "full"]:
                continue
            hold = involve(joint)[row, opener]
            ready = event & (lead >= 16)
            _, beta = fit(z[row, y], ready, None, s, masks=[(tr & event, te) for tr, te in masks], coefficients=True)
            alt = involve(joint / (1 + np.exp(-np.einsum("npc,nc->np", z[:, :40], beta))))
            alt[row, opener] = -np.inf
            cam = alt.argmax(1)
            hit = (cam == actor) | (cam == victim)
            for margin in [0, 0.1, 0.2, 0.3]:
                switch = alt[row, cam] - hold > margin
                usable = np.where(switch, hit & ready, stay)
                delta = usable.astype(float) - stay
                boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        margin=margin,
                        cuts=switch.sum(),
                        miss=sum(switch & ~hit),
                        late=sum(switch & hit & ~ready),
                        timely=sum(switch & hit & ready),
                        lead64=sum(switch & hit & (lead >= 64)),
                        total=usable.sum(),
                        expected=np.where(switch, alt[row, cam], hold).sum(),
                        stay=stay.sum(),
                        gain=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
        for task in losses["base"]:
            keep = event if task in ["identity", "side"] else np.ones(n, bool)
            if task != "side":
                refrow = old.query("split==@split and task==@task and ref=='current'").iloc[0]
                np.testing.assert_allclose(losses["base"][task][keep].mean(), refrow.brier, atol=1e-7)
            for name, ref in [
                ("fire", "base"),
                ("damage", "fire"),
                ("full", "damage"),
                ("full", "base"),
                ("full", "swap"),
            ]:
                err = losses[name][task]
                delta = err - losses[ref][task]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / np.bincount(s, weights=keep)[draws].sum(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=keep.sum(),
                        brier=err[keep].mean(),
                        baseline=losses[ref][task][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    for name, records in [("scores", rows), ("calls", calls)]:
        df = pd.DataFrame(records)
        print(df.query("split=='series'").to_string(index=False))
        df.to_csv(OUT / f"worldrelaypeekcues16_{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
