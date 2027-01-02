"""Development trade risk per surviving teammate at first firearm death."""

import numpy as np
import pandas as pd
from worldrelaypeekshotcontrol16 import OUT, degrees, development, logistic


def cohort():
    with np.load(OUT / "exactgrid-local.npz") as f:
        r, t, k, v = [f[c] for c in ["r", "tick", "killer", "victim"]]
        ix = np.flatnonzero(f["offsets"] == -1).item()
        x = f["x"][:, ix]
        assert f["present"][:, ix].all()
    with np.load(OUT / "riebeckite_local/crocoitefeedray-sight-local.npz") as f:
        idx = pd.MultiIndex.from_arrays([f[c] for c in "rtpw"]).get_indexer(pd.MultiIndex.from_arrays([r, t, k, v]))
        keep = idx >= 0
        print("matched", keep.sum())
        r, t, k, v, x, idx = [a[keep] for a in (r, t, k, v, x, idx)]
        view = f["view"][idx, np.flatnonzero(f["hs"] == -1).item()]
    peers = np.arange(5) + 5 * (v[:, None] // 5)
    peers = peers[peers != v[:, None]].reshape(-1, 4)
    i = np.arange(len(r))[:, None]
    aim = degrees(x)[i, peers, k[:, None]]
    dist = np.linalg.norm(x[i, peers, :3] - x[i, k[:, None], :3], axis=2)
    visible = view[i, peers, k[:, None]] & (x[i, peers, 14] < 0.1)
    close = np.exp(-aim / 10)
    z = np.stack(
        [
            np.ones_like(aim),
            aim / 180,
            close,
            visible,
            visible * close,
            np.exp(-dist / 600),
            x[i, peers, 5] / 100,
            np.broadcast_to(x[i, k[:, None], 5] / 100, aim.shape),
        ],
        axis=2,
    )
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    records = []
    for row, stamp, target, team in zip(r, t, k, peers):
        a, b = np.searchsorted(e[:, 0], [row, row + 1])
        _, tick, src, dst, gun, kind, _ = e[a:b].T
        before = (tick >= stamp - 32) & (tick < stamp)
        records.append(
            [
                np.isin(team, src[m])
                for m in [
                    before & (gun == 1) & (kind == 0) & (dst == target),
                    before & (gun == 1) & (kind == 2),
                    before & (kind == 3),
                    (tick > stamp) & (tick <= stamp + 64) & (kind == 1) & (dst == target),
                ]
            ]
        )
    hit, fire, step, y = np.array(records).transpose(1, 0, 2)
    print("trades", y.sum())
    assert (y.sum(1) <= 1).all()
    return r, idx, k, peers, z, hit, fire, step, y


def main():
    r, _, _, _, z, hit, fire, step, y = cohort()
    i = np.arange(len(r))[:, None]
    d = development()[0].iloc[r]
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    base = np.dstack([z, hit])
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
            ("geometry", z, "geometry"),
            ("damage", base, "geometry"),
            ("fire", np.dstack([base, fire]), "damage"),
            ("swap", np.dstack([base, np.roll(fire, 1, axis=1)]), "damage"),
            ("step", np.dstack([base, fire, step]), "fire"),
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
                    top100=good[top].sum(),
                    forecast=p.max(1)[top].mean(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentradersight16_scores.csv", index=False)


if __name__ == "__main__":
    main()
