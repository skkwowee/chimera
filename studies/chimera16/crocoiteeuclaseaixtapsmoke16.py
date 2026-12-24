"""First-tap smoke mask controls preserving live sightline counts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapfinish16 import OUT, compare, data, designs, folds, grid, labels, store


def controls(o, z):
    x = o["x"][:, 32]
    live = x[:, :, 0] > 0
    j = o["j"]
    m = np.arange(len(j))
    ts = np.arange(10) < 5
    relevant = (ts[None, :, None] & (np.arange(10) == j[:, None])[:, None, :]) | (
        (~ts & (np.arange(10) != j[:, None]))[:, :, None] & ts[None, None, :]
    )
    eligible = live[:, :, None] & live[:, None, :] & relevant & z["wall0"]
    masked = eligible & z["smoke0"]
    n = eligible.sum((1, 2))
    count = masked.sum((1, 2))
    mixed = (count > 0) & (count < n)
    print("open, screened, mixed", sum(n > 0), sum(count > 0), mixed.sum())
    model = designs(o, z)
    fields = np.c_[n, count, count / n.clip(1), count > 0]
    out = {name: model[name] for name in ["base", "current", "flash"]}
    out["counts"] = np.c_[model["base"], fields]
    out["dry_counts"] = np.c_[model["flash"], fields]
    out["real_counts"] = np.c_[model["current"], fields]
    out["global"] = designs(o, dict(z, smoke0=np.broadcast_to((count > 0)[:, None, None], eligible.shape)))["current"]
    out["stale"] = designs(o, dict(z, smoke0=z["smoke-16"]))["current"]
    rng = np.random.default_rng(891)
    for seed in range(24):
        fake = z["smoke0"].copy()
        for row in m[mixed]:
            mask = eligible[row]
            fake[row][mask] = rng.permutation(fake[row][mask])
        np.testing.assert_array_equal((fake & eligible).sum((1, 2)), count)
        out["perm" + str(seed)] = designs(o, dict(z, smoke0=fake))["current"]
    return out, mixed


if __name__ == "__main__":
    b, d, src, n, _ = data()
    with np.load(store("tap")) as a, np.load(store("ray")) as ray:
        take = a["actual"]
        o = {k: a[k][take] for k in ["r", "tick", "x", "age", "j", "kit"]}
        z = {k: ray[k][take] for k in ray.files if k.endswith("0") or k.endswith("-16")}
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    r = o["r"]
    j = np.arange(len(r))
    y = labels(d, o)[:, 0]
    xs, mixed = controls(o, z)
    series = d.iloc[r].series.to_numpy()
    rows = []
    for k, tr, te in folds(b, np.array([lookup[x] for x in code[r]])):
        assert not tr[te, j].any()
        losses = {}
        for name, x in xs.items():
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            p = grid(x, y * 0.998 + 0.001, tr, pen)[te, j]
            losses[name] = np.c_[(p - y) ** 2]
        keep = np.unique(series)[:, None] != series
        refit = {}
        for name in ["current", "global", "base", "flash", "stale"]:
            x = xs[name]
            masks = (keep[:, None, :] & tr[None, :, :]).reshape(-1, len(y))
            pen = np.full((len(masks), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            probs = grid(x, y * 0.998 + 0.001, masks, pen).reshape(len(keep), len(tr), len(y))[:, te, j]
            refit[name] = ((probs - y) ** 2 * keep).sum(1) / keep.sum(1)
        np.testing.assert_allclose(
            refit["current"][(~keep[:, mixed]).any(1)], refit["global"][(~keep[:, mixed]).any(1)]
        )
        perms = np.stack([losses.pop("perm" + str(s)) for s in range(24)])
        losses["permuted"] = perms.mean(0)
        pairs = [("current", tag) for tag in ["base", "flash", "counts", "global", "stale", "permuted"]] + [
            ("real_counts", "dry_counts"),
            ("real_counts", "counts"),
        ]
        for scope, mask in [("first", r >= 0), ("mixed", mixed)]:
            if len(np.unique(series[mask])) < 3:
                continue
            batch = []
            compare(batch, d, r, mask, 0, scope, k[:-1], losses, pairs, ["finish"])
            for row, (one, two) in zip(batch, pairs, strict=True):
                diff = losses[one] - losses[two]
                drop = [diff[mask & (series != s)].mean() for s in np.unique(series[mask])]
                row.update(drop_min=min(drop), drop_max=max(drop), positives=y[mask].sum())
                if scope == "first" and one in refit and two in refit:
                    delta = refit[one] - refit[two]
                    row.update(refit_min=delta.min(), refit_max=delta.max())
                rows.append(row)
        print(k, perms.mean((1, 2)).min(), perms.mean((1, 2)).max())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapsmoke.csv", index=False, float_format="%.10f")
