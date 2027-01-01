"""Early versus delayed first switches with identical conditional victim forecasts."""

import numpy as np
import pandas as pd
from worldrelaybranch16 import inputs
from worldrelaytarget16 import OUT, rotate
from worldrelaywho16 import choose


def run():
    frame, groups, wt, s, state, candidates, ok, code, identity, when = inputs()
    n = len(frame)
    t = np.arange(n)
    rounds = np.unique(groups).size
    event = code == 0
    late = event & (when >= 16)
    truth = identity & late[:, None]
    assert np.unique(groups[late]).size == 74 and np.all((when[event] > 0) & (when[event] <= 64))
    teams = frame.pair.str.split("|", regex=False)
    order = np.lexsort((t, frame.clock.to_numpy()))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(x):
        return np.bincount(s, weights=x)[sample].sum(1)

    rows = []
    for label, fold in [("series", s % 5), ("maps", frame["map"].to_numpy()), ("teams", frame.pair.to_numpy())]:
        splits = []
        fraction = np.zeros(n)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if label == "teams":
                held = set(teams[te].explode())
                tr &= teams.map(held.isdisjoint).to_numpy()
                assert held.isdisjoint(teams[tr].explode())
            assert not np.isin(s[tr], s[te]).any() and late[tr].any()
            fraction[te] = wt[tr & late].sum() / wt[tr & event].sum()
            splits.append((tr, te))

        def fit(x, m, sel, y, splits=splits):
            return choose(x, m, sel, y, wt, splits, np.ones((1, x.shape[-1])))[0]

        def risk(labels, k):
            x = (state[:, None, None, :] * np.eye(k)[None, :, :, None]).reshape(n, k, -1)
            return fit(x, np.ones((n, k), bool), np.ones(n, bool), np.eye(k)[labels])[:, 0]

        choice = fit(candidates, ok, event, identity)
        pooled = risk(code, 6) * fraction
        timed = risk(np.where(event & ~late, 6, code), 7)
        wrong = choice[t[:, None], rotate(np.pad(ok, ((0, 0), (0, 6))))[:, :4]] * ok
        for name, p, who in [("pooled", pooled, choice), ("timed", timed, choice), ("rotated", timed, wrong)]:
            q = who * p[:, None]
            np.testing.assert_allclose(q.sum(1), p, atol=1e-6)
            assert not q[~ok].any()
            loss = ((truth - q) ** 2).sum(1) + (p - late) ** 2
            if name == "pooled":
                ref = loss
            diff = loss - ref
            lo, hi = np.quantile(boot(wt * diff) / boot(wt), [0.025, 0.975])
            best = q.argmax(1)
            score = q.max(1)
            for cutoff in [0.025, 0.05, 0.10]:
                eligible = order[score[order] >= cutoff]
                sel = eligible[np.unique(groups[eligible], return_index=True)[1]]
                hit = sel[truth[sel, best[sel]]]
                assert np.unique(groups[sel]).size == len(sel)
                rows.append(
                    dict(
                        split=label,
                        model=name,
                        cutoff=cutoff,
                        rounds=rounds,
                        late_rows=late.sum(),
                        identified=truth[t, best].sum(),
                        brier=np.average(loss, weights=wt),
                        delta=np.average(diff, weights=wt),
                        low=lo,
                        high=hi,
                        calls=len(sel),
                        expected=score[sel].sum(),
                        hits=len(hit),
                        too_soon=identity[sel, best[sel]].sum() - len(hit),
                        false20=20 * (len(sel) - len(hit)) / rounds,
                        coverage=len(hit) / 74,
                        lead=np.median(when[hit]) if len(hit) else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out[out.cutoff == 0.05].to_string(index=False))
    out.to_csv(OUT / "worldrelaylate16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
