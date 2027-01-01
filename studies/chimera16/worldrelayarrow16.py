"""Freeze opening pair mass and estimate first-damage direction within each pair."""

import numpy as np
import pandas as pd
from worldrelaychoice16 import OUT, choice, context, first, observations, threshold
from worldrelaycrossing16 import false_cut, fit
from worldrelaypov16 import outcomes


def direction(x, y, shooter, w, s, outer):
    valid = (y < 25) & (shooter >= 0)
    row = np.arange(len(y))
    target = shooter < 5
    _, beta = fit(
        x[row, y.clip(max=24)],
        target,
        None,
        s,
        masks=[(tr & valid, te) for tr, te in outer],
        sample_weight=w,
        coefficients=True,
    )
    return 1 / (1 + np.exp(-np.einsum("npc,nc->np", x, beta)))


def evaluate(tracking=None, *, timing=None):
    d, (base, selected, bank), lag, pair, _ = observations(range_grid=True, field=context, tracking=tracking)
    r = d.key.to_numpy()
    t = d.seconds.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, idx, count = np.unique(r, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    label = d.opening_pair_label.to_numpy()
    y = np.where(lag > 192, 26, np.where((lag < 16) | (label < 0), 25, label))
    original = pair & (lag >= 16) & (lag <= 192)
    assert (original <= (selected == y)).all()
    print(
        "valid, early/tied, quiet, recovered", sum(y < 25), sum(y == 25), sum(y == 26), sum((selected == y) & ~original)
    )
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    shooter, death, trade, traded = outcomes(r, y)
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        outer = []
        values = np.zeros((len(y), 25))
        calls = {name: np.zeros(len(y), bool) for name in ["sixth", "false5"]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            outer.append((tr, te))
            ids = np.flatnonzero(tr | te)
            train = tr[ids]
            test = te[ids]
            g = s[ids] % 4
            masks = [(train, test)] + [(train & (g != h), train & (g == h)) for h in np.unique(g[train])]
            assert all(not np.isin(s[ids][a], s[ids][b]).any() for a, b in masks)
            probs = choice(bank["forward"][ids], y[ids], w[ids], masks)[:, :25]
            rank = np.argsort(-probs, axis=1)[:, :2]
            top = probs.max(1)
            values[te] = probs[test]
            correct = rank[train, 0] == y[tr]
            for name, cut in [
                ("sixth", threshold(r[tr], top[train], 6)),
                ("false5", false_cut(r[tr], t[tr], top[train], correct)),
            ]:
                calls[name][te] = first(r[te], t[te], top[test], cut)
        a, b = np.divmod(np.arange(25), 5)
        b += 5
        z = bank["forward"][:, :25]
        align = z[:, :, 2:4]
        valid = (y < 25) & (shooter >= 0)
        assert ((shooter[valid] == a[y[valid]]) | (shooter[valid] == b[y[valid]])).all()
        tied = (y < 25) & ~valid
        tie = np.zeros(len(y))
        for tr, te in outer:
            tie[te] = (w[tr & tied].sum() + 0.5) / (w[tr & (y < 25)].sum() + 1)

        def design(v):
            return np.concatenate([np.ones_like(v[:, :, :1]), v[:, :, 2:-2:2] - v[:, :, 3:-2:2]], axis=2)

        mass = values * (1 - tie[:, None])

        def marginal(score):
            return np.c_[score[:, :, 0].reshape(-1, 5, 5).sum(2), score[:, :, 1].reshape(-1, 5, 5).sum(1)]

        facing = marginal(values[:, :, None] * align).argmax(1)
        u = np.arange(len(y))
        models = ["ratio", "side", "aim", "current", "forward", "reverse", "swap"] if tracking is None else list(bank)
        if timing is not None:
            estimates = timing(z, design(z), y, shooter, w, s, outer, lag)
            models = list(estimates)
        for name in models:
            if timing is not None:
                p = estimates[name]
            elif name == "ratio":
                p = align[:, :, 0] / align.sum(2)
            elif name in ("aim", "side"):
                p = direction(design(z)[:, :, : 2 if name == "aim" else 1], y, shooter, w, s, outer)
            else:
                p = direction(design(bank[name][:, :25]), y, shooter, w, s, outer)
            edge = mass[:, :, None] * np.stack([p, 1 - p], 2)
            outgoing = marginal(edge)
            np.testing.assert_allclose(outgoing.sum(1) + values.sum(1) * tie, values.sum(1), atol=1e-6)
            pick = outgoing.argmax(1)
            best = edge.reshape(len(y), 50).argmax(1)
            correct = valid & (best == 2 * y + (shooter >= 5))
            home = p[u, y.clip(max=24)].clip(1e-7, 1 - 1e-7)
            loss = -np.log(np.where(shooter < 5, home, 1 - home))
            if name == models[0]:
                baseline = loss
            diff = w * valid * (loss - baseline)
            low, high = np.quantile(boot(diff) / boot(w * valid), [0.025, 0.975])
            diagnostic = {}
            if timing is not None:
                for key, mask in [("short", valid & (lag <= 64)), ("long", valid & (lag > 64))]:
                    diagnostic[key] = np.average(loss[mask], weights=w[mask])
            for policy, c in calls.items():
                hit = c & (pick == shooter)
                ref = c & (facing == shooter)
                lo, hi = np.quantile(boot(hit.astype(int) - ref), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        policy=policy,
                        events=valid.sum(),
                        ties=tied.sum(),
                        conditional_logloss=np.average(loss[valid], weights=w[valid]),
                        delta=diff.sum() / w[valid].sum(),
                        low=low,
                        high=high,
                        calls=c.sum(),
                        facing=ref.sum(),
                        shooter=hit.sum(),
                        expected=outgoing[u, pick][c].sum(),
                        edge=sum(c & correct),
                        half=sum(hit & (lag >= 32)),
                        lead=np.median(lag[hit]),
                        gain_low=lo,
                        gain_high=hi,
                        **diagnostic,
                    )
                )
    return pd.DataFrame(rows)


def run():
    df = evaluate()
    old = pd.read_csv(OUT / "worldrelaypov16_scores.csv")
    for k, j in [("calls", "calls"), ("facing", "shooter")]:
        np.testing.assert_array_equal(df[df.model == "forward"][k], old[old.model == "facing"][j])
    print(df[df.policy == "sixth"].to_string(index=False))
    df.to_csv(OUT / "worldrelayarrow16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
