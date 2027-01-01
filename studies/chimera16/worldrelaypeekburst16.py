"""Recent discharges versus silent candidates for first damage after opening."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekrange16 import OUT, choice, damage, inputs, inventory, models


def history(d, i, j, z):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(d)
    counts = np.zeros((n, 10, 3))
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, _, gun, kind, _ = log[lo:hi].T
        dt = t - row.tick
        use = (gun == 1) & (kind == 2) & (a >= 0) & (a < 10)
        for h, (start, end) in enumerate([(-16, 0), (-16, -1), (-33, -17)]):
            mask = use & (dt >= start) & (dt <= end)
            shots = np.unique(np.c_[a[mask], t[mask]], axis=0)
            counts[u, :, h] = np.bincount(shots[:, 0], minlength=10)
    r = np.arange(n)[:, None]
    live = np.arange(10) != d.v.to_numpy()[:, None]
    peer = rotate(live)
    assert live[r, peer][live].all()

    def design(count, interact=True):
        extra = []
        for slot, aim, clear in [(i, 5, 7), (j, 6, 8)]:
            c = count[r, slot]
            active = c > 0
            extra.extend([active, c >= 2, c.clip(max=5) / 5])
            if interact:
                extra.extend([active * z[:, :40, aim], active * z[:, :40, clear], active * z[:, :40, aim + 4]])
        return np.concatenate(
            [z[:, :, :-2], np.pad(np.stack(extra, 2), ((0, 0), (0, 1), (0, 0))), z[:, :, -2:]], axis=2
        )

    now = counts[:, :, 0]
    return counts, dict(
        base=z,
        count=design(now, False),
        full=design(now),
        prior=design(counts[:, :, 1]),
        stale=design(counts[:, :, 2]),
        swap=design(now[r, peer]),
    )


def run():
    d, _, s, teams, pair, _, features, i, j = inputs()
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    z = inventory(d, i, j, bank["own"])["full"]
    counts, design = history(d, i, j, z)
    y = damage(d, i, j)
    truth = np.eye(41)[y]
    opener = i == d.k.to_numpy()[:, None]
    recent = counts[np.arange(n)[:, None], i, 0]
    groups = dict(
        opener=opener, silent=~opener & (recent == 0), single=~opener & (recent == 1), multiple=~opener & (recent >= 2)
    )
    assert np.all(sum(a.astype(int) for a in groups.values()) == 1)
    actual = {key: (mask * truth[:, :40]).sum(1) for key, mask in groups.items()}
    print("counts", {key: val.sum() for key, val in actual.items()})
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekrange16_scores.csv")
    rows = []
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
        for key, x in design.items():
            pred = choice(x, y, np.ones(n), masks)
            joint = pred[:, :40]
            cond = joint / joint.sum(1, keepdims=True)
            loss = dict(joint=((pred - truth) ** 2).sum(1), identity=((cond - truth[:, :40]) ** 2).sum(1))
            for name, mask in groups.items():
                loss[name] = ((joint * mask).sum(1) - actual[name]) ** 2
            losses[key] = loss
        for task in losses["base"]:
            keep = y < 40 if task == "identity" else np.ones(n, bool)
            if task in ["joint", "identity"]:
                record = old.query(
                    "split==@split and task==@task and label=='hit' and model=='gun' and ref=='base'"
                ).iloc[0]
                np.testing.assert_allclose(losses["base"][task][keep].mean(), record.baseline, atol=1e-7)
            denom = np.bincount(s, weights=keep)[draws].sum(1)
            for key, ref in [
                ("count", "base"),
                ("full", "base"),
                ("full", "count"),
                ("full", "prior"),
                ("full", "stale"),
                ("full", "swap"),
            ]:
                err = losses[key][task]
                delta = err - losses[ref][task]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=key,
                        ref=ref,
                        n=keep.sum(),
                        events=actual[task].sum() if task in actual else sum(y < 40),
                        brier=err[keep].mean(),
                        baseline=losses[ref][task][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(df.query("split=='series' and (task=='joint' or ref=='base')").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekburst16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
