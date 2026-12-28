"""First hit before competing exits on the full +32 landmark. Development only."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from scipy.special import expit
from worldregroup16 import compare, fit, folds
from worldreplymovers16 import aux, designs


def main():
    with np.load(OUT / "exactfield-local.npz") as z:
        t = dict(z)
    with np.load(OUT / "exactgrid-local.npz") as z:
        remaining = z["remaining"]
        np.testing.assert_array_equal(z["r"][t["g"]], t["r"])
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    d = development()[0]
    ix = np.flatnonzero((t["age"] == 32) & ~t["now"][:, :, 13].any(1))
    r, k = t["r"][ix], t["k"][ix]
    assert len(np.unique(r)) == len(r)
    q = np.arange(len(r))
    live = t["now"][ix, :, 5] > 0
    f = np.where(live & (np.arange(10) // 5 != k[:, None] // 5))[1].reshape(-1, 4)
    win = (d.win.to_numpy()[r] == (k < 5)).astype(float)
    end = remaining[t["g"][ix]] - 32
    assert (end >= 0).all()
    plant = np.full(len(ix), np.nan)
    for (s, m), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        plant[ids] = (
            np.load(DEST / "clock_local" / f"{s}_{m}.npy")[d.iloc[r[ids]]["round"].to_numpy() - 1, 0]
            - t["clock"][ix[ids]] * 64
        )
    assert not (plant <= 0).any()
    stop = np.minimum(end, np.where(plant > 0, plant, np.inf))
    times = np.full((len(ix), 4), 97)
    for j, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - t["tick"][ix[j]] - 32
        death = dt[(dt > 0) & (kind == 1)].min(initial=97)
        stop[j] = min(stop[j], death)
        hit = (kind == 0) & (gun == 1) & (hp > 0) & (b == k[j]) & (dt > 0) & (dt <= 96) & (dt <= stop[j])
        for i, actor in enumerate(f[j]):
            times[j, i] = dt[hit & (a == actor)].min(initial=97)
    first = times.min(1)
    tied = (times == first[:, None]) & (first[:, None] <= 96)
    y = tied / tied.sum(1, keepdims=True).clip(1)
    early = y * (first[:, None] <= 32)
    late = y - early
    exit_early = (first > 32) & (stop <= 32)
    still = (first > 32) & (stop > 32)
    assert np.all(early.sum(1) + exit_early + still == 1)
    assert not late[~still].any()
    bank = designs(t, ix, k, f, q, (32,))
    context = bank["both"][2]
    rows, calls = [], []
    u = np.repeat(q, 4)
    n = len(load_forecasts()[0])
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, n, split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)

        def model(x, label, idx, mask=True, train=train):
            return np.vstack(
                [
                    fit(x, label, idx, (train[l : l + 4] & mask).astype(float), True, pen=30)
                    for l in range(0, len(train), 4)
                ]
            )

        def predict(x, label, mask=True, fold=fold):
            co = model(x, label.ravel(), u, mask)
            rate = np.exp((x * co[fold[u]]).sum(1)).reshape(-1, 4)
            return rate / (1 + rate.sum(1, keepdims=True))

        def binary(x, label, mask=True, fold=fold):
            return expit((x * model(x, 0.998 * label + 0.001, q, mask)[fold]).sum(1))

        # Survival to +64 is a target only. No future data enter the design.
        scores = {key: {} for key in ["early", "late", "any"]}
        obs = np.c_[early.sum(1), exit_early, late.sum(1)]
        co = model(np.c_[context, obs], 0.998 * win + 0.001, q)[fold]
        raw = (context * co[:, :-3]).sum(1)
        shift = expit(raw[:, None] + co[:, -3:]) - expit(raw)[:, None]

        def loss(p):
            return ((p - win) ** 2)[:, None]

        winners = dict(direct=loss(binary(context, win)))
        for name in ["static", "shooter", "opener", "both", "reverse", "peer", "direct"]:
            x = bank["both" if name == "direct" else name][1]
            hazard = binary(bank["both" if name == "direct" else name][2], exit_early, first > 32)
            e = predict(x, early)
            rest = 1 - e.sum(1)
            competing = rest * hazard
            later = predict(x, late, still) * (rest - competing)[:, None]
            allhit = e + later
            assert (allhit.sum(1) + competing <= 1 + 1e-9).all()
            if name == "direct":
                later = predict(x, late)
                allhit = predict(x, y)
            else:
                winners[name] = loss(expit(raw) + (shift * np.c_[e.sum(1), competing, later.sum(1)]).sum(1))
            for role, p, label in [("early", e, early), ("late", later, late), ("any", allhit, y)]:
                err = p - label
                gap = err.sum(1) ** 2
                scores[role][name] = np.c_[(err**2).sum(1) + gap, gap]
                best = p.argmax(1)
                for threshold in [0.1, 0.25, 0.5]:
                    take = use & (p.max(1) >= threshold)
                    ok = take & (label[q, best] == 1)
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            role=role,
                            threshold=threshold,
                            reads=use.sum(),
                            events=label[use].sum(),
                            exits=(exit_early & use).sum(),
                            remaining=(still & use).sum(),
                            ties=(use & (tied.sum(1) > 1)).sum(),
                            expected=p[use].sum(),
                            calls=take.sum(),
                            correct=ok.sum(),
                            false=(take & ~ok).sum(),
                            forecast=p.max(1)[take].sum(),
                            half=(ok & (first >= 32)).sum(),
                            one=(ok & (first >= 64)).sum(),
                        )
                    )
        for role, results in scores.items():
            tests = [("both", key) for key in results if key != "both" and not (role == "early" and key == "direct")]
            compare(rows, d, r, use, 32, role, split, results, tests, ["identity", "event"])
        for name, p in zip(
            ["neural", "aux", "sham"], aux(context, win, y.sum(1), train, fold, use)[:, :, 0].T, strict=True
        ):
            winners[name] = loss(p)
        compare(
            rows,
            d,
            r,
            use,
            32,
            "value",
            split,
            winners,
            [("both", "direct"), ("both", "static"), ("aux", "neural"), ("aux", "sham"), ("aux", "direct")],
            ["winner"],
        )
        print(split, use.sum(), obs[use].sum(0), flush=True)
    for key, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worldreplyrisk16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
