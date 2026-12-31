"""Matched paired-side round predictions from quiet preplant clocks. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldinjuryheads16 import predict
from worldpreaim16 import fit
from worldsoloclock16 import OUT, main


def study(z, meta, keep, d, design, live, rounds, first, log, sight, f, projected):
    n = len(d)
    x = design["motion"]
    win = d.win.to_numpy().astype(float)
    y = np.r_[win, 1 - win]
    cnt = live.reshape(n, 2, 5).sum(2)
    advantage = np.sign(cnt[:, 0] - cnt[:, 1])
    sign = np.r_[advantage, -advantage]
    dt = z["died"][keep]
    died = (dt <= 128) & (dt < meta["delay"][keep, None] * 64) & (dt <= z["remaining"][keep, None])
    assert not (died & ~live).any()
    losses = died.reshape(n, 2, 5).sum(2)
    multiple = losses.max(1) >= 2
    t, ct = (losses > 0).astype(int).T
    bits = np.r_[2 * t + ct + 4 * multiple, 2 * ct + t + 4 * multiple]
    state = np.eye(8)[bits]
    print("clocks rounds states", n, rounds.max() + 1, np.bincount(bits[:n], minlength=8))
    net = np.tile([0.0, 1.0, -1.0, 0.0], 2)
    assert np.array_equal(net[bits[:n]], -net[bits[n:]])
    flip = np.array([0, 2, 1, 3, 4, 6, 5, 7])
    np.testing.assert_array_equal(flip[bits[:n]], bits[n:])
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    rows = []

    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)

        blocks = [(np.tile(tr, 2), np.tile(te, 2)) for tr, te in masks]
        ww = np.tile(wt, 2) / 2
        group = np.tile(ids, 2)
        scores = predict(x, y, state, np.ones(2 * n), np.tile(train, (1, 2)) * ww, np.tile(test, (1, 2)), details=True)
        assert np.isfinite(scores).all()
        raw = dict(direct=scores[:, 0], aux=scores[:, 1], joint=scores[:, 2], independent=scores[:, 3])
        raw["linear"] = fit(x, y, None, group, masks=blocks, sample_weight=ww)
        probs = scores[:, 7:]
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        shared = (probs[:n] + probs[n:, flip]) / 2
        paired = np.vstack([shared, shared[:, flip]])
        # A one-for-one exchange is state 3. No claim of linked timing.
        for name, extra in [("hybrid", False), ("exchange", True)]:
            values = np.zeros((2 * n, 8))
            events = net[bits, None]
            if extra:
                events = np.c_[events, sign * (bits == 3), net[bits] * (bits >= 4), sign * (bits == 7)]
            for tr, te in blocks:
                observed = events.copy()
                observed[~tr] = 0
                _, co = fit(np.c_[x, observed], y, None, group, masks=[(tr, te)], sample_weight=ww, coefficients=True)
                width = x.shape[1]
                logit = (x[te] * co[te, :width]).sum(1, keepdims=True) + co[te, width, None] * net
                if extra:
                    logit[:, 3] += co[te, width + 1] * sign[te]
                    logit[:, 4:] += co[te, width + 2, None] * net[4:]
                    logit[:, 7] += co[te, width + 3] * sign[te]
                values[te] = expit(logit)
            raw[name] = (paired * values).sum(1)
            if not extra:
                raw["unshared"] = (probs * values).sum(1)
        loss = {}
        for name, p in raw.items():
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1.000001)).all()
            aligned = (p[:n] + 1 - p[n:]) / 2
            np.testing.assert_allclose(aligned + (p[n:] + 1 - p[:n]) / 2, 1)
            loss[name] = (aligned - win) ** 2
            loss[name + "_raw"] = ((p[:n] - win) ** 2 + (p[n:] - 1 + win) ** 2) / 2
            np.testing.assert_allclose(loss[name + "_raw"] - loss[name], (p[:n] + p[n:] - 1) ** 2 / 4, atol=1e-10)
        comparisons = [(k, k + "_raw") for k in raw] + [
            ("joint", "direct"),
            ("aux", "direct"),
            ("joint", "aux"),
            ("joint", "independent"),
            ("hybrid", "unshared"),
            ("hybrid", "linear"),
            ("exchange", "hybrid"),
            ("exchange", "linear"),
            ("joint", "linear"),
        ]
        for label, subset in [
            ("all", np.ones(n, bool)),
            ("larger", cnt.min(1) >= 2),
            ("unequal", (cnt.min(1) >= 2) & (advantage != 0)),
        ]:
            w = wt * subset
            totals = np.bincount(ids, weights=w)
            for model, ref in comparisons:
                diff = loss[model] - loss[ref]
                sums = np.bincount(ids, weights=w * diff)
                low, high = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=label,
                        n=subset.sum(),
                        model=model,
                        ref=ref,
                        brier=w @ loss[model] / w.sum(),
                        reference=w @ loss[ref] / w.sum(),
                        delta=w @ diff / w.sum(),
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldpaired16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=study, all_sizes=True)
