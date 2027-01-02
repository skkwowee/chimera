"""Project joint motion from the opening tick under frozen smoke."""

import numpy as np
import pandas as pd
from worldrelayopentradersight16 import OUT, cohort, development, logistic


def movement():
    r, idx, k, peers, z, hit, fire, step, y = cohort()
    with np.load(OUT / "riebeckite_local/crocoitefeedray-sight-local.npz") as f:
        h = np.flatnonzero(f["hs"] == 0).item()
        ix = (idx[:, None], h, peers, k[:, None])
        now = f["view"][ix]
        moves = f["moves"][ix].astype(float)
    with np.load(OUT / "exactgrid-local.npz") as f:
        a = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][a], r)
        off = np.searchsorted(f["offsets"], [-8, 0])
        present = f["present"][a[:, None], off].all(1)
        keep = present[np.arange(len(r)), k] & present[np.arange(len(r))[:, None], peers].all(1)
        print("complete", keep.sum())
        r, k, peers, z, hit, fire, step, y, now, moves, a = [
            arr[keep] for arr in (r, k, peers, z, hit, fire, step, y, now, moves, a)
        ]
        print("retained trades", y.sum())
        old, x = f["x"][a[:, None], off].transpose(1, 0, 2, 3)
    i = np.arange(len(r))[:, None]
    delta = (x - old)[:, :, :2]
    speed = np.linalg.norm(delta, axis=-1) / 32
    gap = x[i, k[:, None], :2] - x[i, peers, :2]
    unit = gap / np.linalg.norm(gap, axis=-1, keepdims=True).clip(min=1)
    approach = ((delta[i, peers] - delta[i, k[:, None]]) * unit).sum(2) / 32
    base = np.dstack(
        [z, hit, fire, step, now, speed[i, peers], np.broadcast_to(speed[i, k[:, None]], now.shape), approach]
    )
    silent = ~fire & ~hit
    print("silent trades", y[silent].sum(), "hidden", (y & ~now).sum())
    forward, reverse = moves[:, :, 0], moves[:, :, 1]
    assert forward.any() and reverse.any()
    return r, k, peers, x, base, forward, reverse, silent, now, y


def main():
    r, _, _, _, base, forward, reverse, silent, now, y = movement()
    i = np.arange(len(r))[:, None]
    d = development()[0].iloc[r]
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        losses = {}
        for model, features, ref in [
            ("speed", base, "speed"),
            ("forward", np.dstack([base, forward]), "speed"),
            ("reverse", np.dstack([base, reverse]), "speed"),
            ("swap", np.dstack([base, np.roll(forward, 1, axis=1)]), "speed"),
        ]:
            p = logistic(features, y, masks)
            loss = ((p - y) ** 2).mean(1)
            losses[model] = loss
            boot = np.bincount(s, loss - losses[ref])[draws].sum(1) / np.bincount(s)[draws].sum(1)
            best = p.argmax(1)
            good = y[i[:, 0], best]
            top = np.argsort(-p.max(1))[:100]
            rows.append(
                dict(
                    split=name,
                    model=model,
                    ref=ref,
                    brier=loss.mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    named=good.sum(),
                    silent_named=(good & silent[i[:, 0], best]).sum(),
                    hidden_named=(good & ~now[i[:, 0], best]).sum(),
                    top100=good[top].sum(),
                    forecast=p.max(1)[top].mean(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentradermotion16_scores.csv", index=False)


if __name__ == "__main__":
    main()
