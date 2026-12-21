"""Does unequal training explain the 5v4 win gap?

For each held series train without its event or either of its teams.
Repeat with only the core, only the additional pool, and both. Also
exclude the test map, then compare fitting just +32 against all landmarks.
Test the same intact 5v4 rounds each time. Development only.
"""

import numpy as np
import pandas as pd
from exactrole16 import design, read
from exactvalue16 import inputs
from fusehunt16 import fit as race
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from popwin16 import fit
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def partners(d, r, n, source, exclude):
    meta = d.iloc[r]
    clash = meta.pair.str.split("|", regex=False)
    left, right = clash.str[0].to_numpy(), clash.str[1].to_numpy()
    assert clash.str.len().eq(2).all()
    event, arena, series = meta.event.to_numpy(), meta["map"].to_numpy(), meta.series.to_numpy()
    for s in np.unique(series):
        test = series == s
        blocked = np.unique(np.r_[left[test], right[test]])
        assert len(blocked) == 2
        train = ~(np.isin(left, blocked) | np.isin(right, blocked) | np.isin(event, event[test]))
        if source != "both":
            train &= (r < n) == (source == "core")
        for name in np.unique(arena[test]) if exclude else [None]:
            a = train & (arena != name)
            b = test & (arena == name) if name else test
            assert a.any() and b.any()
            assert not (a & b).any() and not set(event[a]) & set(event[b])
            yield a, b


def components(d):
    t = read()
    r, k = t["r"], t["k"]
    forms, label = design(t)
    base = inputs(d, t, forms)["base"]
    groups = np.repeat(np.arange(len(r)), 4)
    y = (d.win.to_numpy(int)[r] == (k < 5)).astype(int)
    dead = t["dying"] <= 320
    net = (dead * np.where(k[:, None] // 5 == np.arange(10) // 5, -1, 1)).sum(1)
    z = np.sign(net) + 1
    role = label[:, 1].reshape(-1, 4)
    truth = np.c_[role, 1 - role.sum(1)]
    return t, base, forms["full"], groups, y, z, truth, label


def run(data, folds, single=False):
    t, x, features, g, y, z, truth, label = data
    age = t["age"]
    m = age == 32
    size = np.zeros(len(y), int)
    p = np.zeros((len(y), 12))
    for a, b in folds:
        if single:
            a = a & m
        b = b & m
        if not b.any():
            continue
        assert not size[b].any() and not (a & b).any()
        size[b] = (a & m).sum()
        q = race(features, label, g, a, b).reshape(-1, 4, 2)[:, :, 1]
        role = np.c_[q, 1 - q.sum(1)]
        sc = StandardScaler().fit(x[a])
        train, test = sc.transform(x[a]), sc.transform(x[b])
        # Approximately offset fewer observations in the value models.
        c = 0.006 * (4 if single else 1)
        economy = fit(train, y[a], c).predict_proba(test)[:, 1]
        reg = fit(np.c_[train, 4 * (z[a] - 1)], y[a], c)
        values = expit(
            (test @ reg.coef_[0, :-1] + reg.intercept_[0])[:, None] + 4 * np.arange(-1, 2) * reg.coef_[0, -1]
        )
        opt = np.c_[np.eye(5) * 4, [5, 5, -5, -5, 0]]
        model = fit(np.c_[train, opt[truth[a].argmax(1)]], z[a], c)
        branch = np.stack([model.predict_proba(np.c_[test, np.tile(o, (b.sum(), 1))]) for o in opt], axis=1)
        pred = np.einsum("ni,nij->nj", role, branch)
        win = (pred * values).sum(1)
        # The two placebos each discard one piece of directional information.
        neutral = (pred[:, 0] + pred[:, 2]) / 2
        equal = neutral * (values[:, 0] + values[:, 2]) + pred[:, 1] * values[:, 1]
        mirror = (pred[:, ::-1] * values).sum(1)
        p[b] = np.c_[role, pred, economy, win, equal, mirror]
    assert (size[m] > 0).all()
    return p[m], size[m]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data = components(d)
    t, _, _, _, won, z, role, _ = data
    r = t["r"]
    m = t["age"] == 32
    idx = r[m]
    rows = []
    for key, source, names, single in (
        ("core", "core", False, False),
        ("extra", "extra", False, False),
        ("both", "both", False, False),
        ("map", "both", True, False),
        ("once", "both", False, True),
    ):
        p, size = run(data, partners(d, r, n, source, names), single)
        np.savez_compressed(OUT / f"exactbridge-{key}-local.npz", r=idx, p=p, size=size)
        print(key, size.min(), size.max(), flush=True)
        if key == "core":
            with np.load(OUT / "exactchain-extra-local.npz") as f:
                sample = f["age"] == 32
                np.testing.assert_array_equal(idx[idx >= n], f["r"][sample])
                np.testing.assert_allclose(
                    p[idx >= n, 5:10],
                    np.c_[f["base_5_full"][sample], f["win_economy"][sample], f["win_base_5_full"][sample]],
                    atol=1e-7,
                )
        for split, use in (("core", idx < n), ("extra", idx >= n), ("all", idx >= 0)):
            diff = setup(d, idx[use])
            target = won[m][use]
            a = p[use]
            current = (a[:, 9] - target) ** 2
            for j, model in ((8, "economy"), (10, "equal_direction"), (11, "reverse_direction")):
                loss = (a[:, j] - target) ** 2
                rows.append(
                    dict(
                        source=key,
                        split=split,
                        ref=model,
                        n=use.sum(),
                        train=size[use].mean(),
                        role=((a[:, :5] - role[m][use]) ** 2).sum(1).mean(),
                        edge=((a[:, 5:8] - np.eye(3)[z[m][use]]) ** 2).sum(1).mean(),
                        forecast=a[:, 9].mean(),
                        won=target.mean(),
                        baseline=loss.mean(),
                        brier=current.mean(),
                        **diff(loss - current),
                    )
                )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactbridge.csv", index=False)
    print(report.query("ref=='economy'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
