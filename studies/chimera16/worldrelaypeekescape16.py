"""Project closing sightlines and test first return deaths at the opening kill."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import rays
from worldrelaypeekbrake16 import history_frames, movement
from worldrelaypeeklate16 import OUT, choice, damage, history, inputs, inventory, models
from worldrelaypeekrole16 import marginal, states


def designs(d, i, j, z):
    poses, left = history_frames(d)
    x = poses[:, 3]
    n = len(d)
    v = movement(poses[:, :4])[1]
    r = np.arange(n)[:, None]
    peer = rotate(x[:, :, 5] > 0)
    shifts = np.stack([v * 0, v, -v, v[r, peer]], 1)
    projected = np.repeat(x[:, None], 4, axis=1)
    projected[:, :, :, :3] += shifts
    frame = d.iloc[np.repeat(np.arange(n), 4)].reset_index(drop=True)
    wall, smoke = rays(frame, projected.reshape(-1, 10, 15), frame.age.to_numpy())
    line = (wall & ~smoke).reshape(n, 4, 10, 10) & (x[:, None, :, 14, None] < 0.1)
    k = d.k.to_numpy()
    target = j == k[:, None]
    current = line[r, 0, i, j]
    watchers = current & target
    exposed = watchers.any(1)
    result = dict(base=z)
    forecasts = {}
    for m, name in enumerate(["still", "forward", "reverse", "swap"]):
        projected_line = line[r, m, i, j]
        escape = exposed & ~(projected_line & target).any(1)
        forecasts[name] = escape
        if m == 0:
            continue
        opens = []
        closes = []
        for a, b, col in [(i, j, 5), (j, i, 6)]:
            now = line[r, 0, a, b]
            future = line[r, m, a, b]
            for flag, cols in [(~now & future, opens), (now & ~future, closes)]:
                cols.extend([flag, flag * z[:, :40, col]])

        def extend(cols):
            extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
            return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)

        if m == 1:
            result["open"] = extend(opens)
        result[name] = extend(opens + closes + [escape[:, None] * target])
    # Observed poses are only used for the following diagnostic.
    actual = poses[:, 4]
    wall, smoke = rays(d, actual, d.age.to_numpy() + 0.25)
    observed = (wall & ~smoke) & (actual[:, :, 14, None] < 0.1)
    alive = actual[np.arange(n), k, 5] > 0
    lost = (watchers & (actual[r, i, 5] <= 0)).any(1)
    valid = exposed & alive & ~lost & (left > 16)
    gone = ~(observed[r, i, j] & target).any(1)
    rows = []
    for name, guess in forecasts.items():
        rows.append(
            dict(
                model=name,
                exposed=sum(exposed),
                opener_dead=sum(exposed & ~alive),
                watcher_dead=sum(exposed & alive & lost),
                eligible=sum(valid),
                actual=sum(valid & gone),
                predicted=sum(valid & guess),
                correct=sum(valid & gone & guess),
                false=sum(valid & guess & ~gone),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekescape16_rays.csv", index=False)
    return result


def run():
    d, lead, s, teams, pair, y, features, i, j, direct = inputs(resources=True)
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    features = designs(d, i, j, burst["count"])
    hit = damage(d, i, j, horizon=64)
    kill = np.where(lead <= 64, y, 40)
    k = d.k.to_numpy()
    win = d.win.to_numpy(copy=True)
    target = j == k[:, None]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    denom = np.bincount(s)[draws].sum(1)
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
        values = marginal(states(i, j, k, "victim"), kill, direct, win, s, masks)
        for label, event in [("hit", hit), ("kill", kill)]:
            truth = np.eye(41)[event]
            opener = (truth[:, :40] * target).sum(1)
            losses = {}
            for name, z in features.items():
                p = choice(z, event, np.ones(n), masks)
                losses[name] = dict(joint=((p - truth) ** 2).sum(1), opener=((p[:, :40] * target).sum(1) - opener) ** 2)
                if label == "kill":
                    losses[name]["winner"] = ((p * values).sum(1) - win) ** 2
            for task, err in losses["forward"].items():
                for ref in ["base", "open", "reverse", "swap"]:
                    old = losses[ref][task]
                    delta = err - old
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / denom
                    low, high = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            label=label,
                            task=task,
                            ref=ref,
                            n=n,
                            opener_events=int(opener.sum()),
                            brier=err.mean(),
                            baseline=old.mean(),
                            delta=delta.mean(),
                            low=low,
                            high=high,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("split=='series'").to_string(index=False))
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(OUT / "worldrelaypeekescape16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
