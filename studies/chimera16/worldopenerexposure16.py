"""Forecast opener sightline status at +64 using only +32 information. Development only."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from worldregroup16 import compare, fit, folds
from worldreplymovers16 import aux, designs


def main():
    with np.load(OUT / "exactfield-local.npz") as z:
        t = dict(z)
    d = development()[0]
    ix = np.flatnonzero((t["age"] == 32) & ~t["now"][:, :, 13].any(1))
    r, k, g = [t[key][ix] for key in ("r", "k", "g")]
    assert len(np.unique(r)) == len(r)
    q = np.arange(len(r))
    live = t["now"][ix, :, 5] > 0
    f = np.where(live & (np.arange(10) // 5 != k[:, None] // 5))[1].reshape(-1, 4)
    win = (d.win.to_numpy()[r] == (k < 5)).astype(float)
    with np.load(OUT / "exactgrid-local.npz") as z:
        np.testing.assert_array_equal(z["r"][g], r)
        assert (z["remaining"][g] >= 64).all()
        assert z["present"][g, np.flatnonzero(z["offsets"] == 64).item()].all()

    def at(age, ids):
        idx = np.flatnonzero(t["age"] == age)
        h = idx[np.searchsorted(t["g"][idx], g[ids])]
        for key in ("g", "r", "tick", "k", "v"):
            np.testing.assert_array_equal(t[key][h], t[key][ix[ids]])
        a = (h[:, None], f[ids], k[ids, None])
        return t["wall"][a] & ~t["smoke"][a] & (t["now"][h[:, None], f[ids], 14] < 0.1)

    history = np.stack([at(age, q).any(1) for age in [0, 16, 32]], 1)
    current = history[:, 2]
    # +64 fields restricted to labels. Any death takes precedence.
    dead = t["dying"][ix].min(1) <= 64
    np.testing.assert_array_equal(~dead, np.isin(g, t["g"][t["age"] == 64]))
    exposed = np.zeros(len(q), bool)
    exposed[~dead] = at(64, q[~dead]).any(1)
    obs = np.c_[dead, exposed].astype(float)
    truth = np.c_[obs, 1 - obs.sum(1)]
    bank = designs(t, ix, k, f, q, (32,))
    contexts = {
        key: np.c_[bank[key][2], history[:, :2]] for key in ["static", "shooter", "opener", "both", "reverse", "peer"]
    }
    # Match a single projected ray to the label timestamp.
    edges = np.full(t["wall"].shape, -1)
    edges[t["e"], t["i"], t["j"]] = np.arange(len(t["e"]))
    src = (ix[:, None], f, k[:, None])
    assert (edges[src] >= 0).all()
    ray = t["options"][edges[src], 0, 1, 2]
    angle = np.exp(-t["angle"][src] / 16)
    contexts["exact"] = np.c_[contexts["static"], ray.any(1), (ray * angle).max(1)]
    context = contexts["both"]
    rows, calls = [], []
    n = len(load_forecasts()[0])
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, n, split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)

        def model(x, label, mask=True, train=train, fold=fold):
            return np.vstack(
                [
                    fit(x, label, q, (train[l : l + 4] & mask).astype(float), True, pen=30)
                    for l in range(0, len(train), 4)
                ]
            )[fold]

        def binary(x, label, mask=True):
            return expit((x * model(x, 0.998 * label + 0.001, mask)).sum(1))

        def loss(p):
            return ((p - win) ** 2)[:, None]

        co = model(np.c_[context, obs], 0.998 * win + 0.001)
        raw = (context * co[:, :-2]).sum(1)
        shift = expit(raw[:, None] + co[:, -2:]) - expit(raw)[:, None]
        winners = dict(direct=loss(binary(context, win)))
        probabilities = {"persist": np.c_[np.zeros(len(q)), current, ~current]}
        # Training-only rates by current state, plus a separate short-history baseline.
        for key, code in [("state", current.astype(int)), ("history", history @ np.array([4, 2, 1]))]:
            freq = np.zeros_like(truth)
            for c in np.unique(code):
                m = train & (code == c)
                rates = (m.astype(float) @ truth + 1) / (m.sum(1, keepdims=True) + 3)
                freq[code == c] = rates[fold[code == c]]
            probabilities[key] = freq
        hazards = {}
        sights = {}
        for key, x in contexts.items():
            exit_prob = binary(x, dead)
            clear = binary(x, exposed, ~dead)
            hazards[key], sights[key] = exit_prob, clear
            probabilities[key] = np.c_[exit_prob, (1 - exit_prob) * clear, (1 - exit_prob) * (1 - clear)]
        for name, left, right in [("death_motion", "both", "static"), ("sight_motion", "static", "both")]:
            hazard, visible = hazards[left], sights[right]
            probabilities[name] = np.c_[hazard, (1 - hazard) * visible, (1 - hazard) * (1 - visible)]
        tests = [("both", key) for key in probabilities if key != "both"] + [
            (key, "static") for key in ["death_motion", "sight_motion", "exact"]
        ]
        scores = {}
        for key, p in probabilities.items():
            np.testing.assert_allclose(p.sum(1), 1)
            diff = (p - truth) ** 2
            scores[key] = np.c_[diff.sum(1), diff]
            winners[key] = loss(expit(raw) + (shift * p[:, :2]).sum(1))
            for name, eligible, j in [
                ("gain", ~current, 1),
                ("loss", current, 2),
                ("stay", current, 1),
                ("death", np.ones_like(current), 0),
            ]:
                sel = use & eligible
                for cutoff in [0.25, 0.5, 0.75]:
                    take = sel & (p[:, j] >= cutoff)
                    ok = take & (truth[:, j] == 1)
                    calls.append(
                        dict(
                            split=split,
                            model=key,
                            role=name,
                            threshold=cutoff,
                            reads=sel.sum(),
                            events=truth[sel, j].sum(),
                            expected=p[sel, j].sum(),
                            calls=take.sum(),
                            correct=ok.sum(),
                            false=(take & ~ok).sum(),
                            forecast=p[take, j].sum(),
                        )
                    )
        for scope, sel in [("all", use), ("open", use & current), ("closed", use & ~current)]:
            compare(rows, d, r, sel, 32, scope, split, scores, tests, ["joint", "death", "exposed", "blocked"])
        for name, p in zip(
            ["neural", "aux", "sham"], aux(context, win, exposed, train, fold, use)[:, :, 0].T, strict=True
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
        print(split, use.sum(), truth[use].sum(0), flush=True)
    for key, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worldopenerexposure16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
