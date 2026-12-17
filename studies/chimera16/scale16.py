"""Learn confidence corrections on inner series, then transfer to a stronger outer forecast."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, history, load_forecasts, make_blocks
from reliability16 import score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import round_weights, weights


def design(d, h, r):
    a, _, z = history(d, h, r)
    b = make_blocks(d, h, r)
    x = np.column_stack([b["state"][:, :16], b["state"][:, 19], b["phase"][:, :10], b["route"], b["economy"]])
    live = z[:, :, -1] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    planted = h[:, -1, 0, 13] > 0
    even = count[:, 0] == count[:, 1]
    full = count.sum(1) == 10
    tie = even & ~full & ~planted
    phase = np.column_stack([tie, full & ~planted, ~even & ~planted, planted]).astype(float)
    assert (phase.sum(1) == 1).all()
    resource = (z[:, :, :3] * live[:, :, None]).reshape(-1, 2, 5, 3).sum(2)
    gap = np.abs(resource[:, 0] - resource[:, 1]).clip(0, 4)
    context = np.column_stack([phase, gap, tie[:, None] * gap, d.seconds / 100])
    action = a[:, :, [1, 3, 4, 7]]

    def role(act):
        v = act.reshape(-1, 2, 5, 4)
        active = live.reshape(-1, 2, 5, 1)
        status = z[:, :, [0, 2, 4, 6]].reshape(-1, 2, 5, 4)
        dev = status - (status * active).sum(2, keepdims=True) / active.sum(2, keepdims=True).clip(min=1)
        return np.column_stack([context, (v * dev * active).sum(2).reshape(len(d), -1)])

    peer = peer_index(live)
    return (
        x,
        tie,
        dict(
            global_scale=np.ones((len(d), 1)),
            phase=phase,
            context=context,
            person=role(action),
            peer=role(action[np.arange(len(d))[:, None], peer]),
        ),
    )


def main():
    dev, _, _ = load_forecasts()
    d, h, r, _ = development()
    x, tie, features = design(d, h, r)
    y = d.win.to_numpy()
    n = len(dev)
    tied = dev[tie[:n]]
    first = tied.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        p = {"base": base, "fixed": np.where(tie[:n], 0.25 + 0.5 * base, base)}
        p.update({k: np.full(n, np.nan) for k in features})
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            groups = pd.factorize(d.series.iloc[tr], sort=True)[0] % 4
            oof = np.full(len(d), np.nan)
            for i in range(4):
                fit, hold = tr[groups != i], tr[groups == i]
                assert not set(d.series.iloc[fit]) & set(d.series.iloc[hold])
                sc = StandardScaler().fit(x[fit])
                model = LogisticRegression(C=0.02, max_iter=500).fit(
                    sc.transform(x[fit]), y[fit], sample_weight=round_weights(d.iloc[fit])
                )
                oof[hold] = model.predict_proba(sc.transform(x[hold]))[:, 1]
            assert np.isnan(oof[te]).all() and np.isfinite(oof[tr]).all()
            w = weights(d.iloc[tr]) * len(tr)
            for mode, f in features.items():
                # Ridge toward an identity transformation. No outer predictions used in fitting.
                a = f[tr] * (oof[tr, None] - 0.5)
                beta = Ridge(alpha=5, fit_intercept=False).fit(a, y[tr] - oof[tr], sample_weight=w).coef_
                factor = (1 + f[te] @ beta).clip(0.25, 1.25)
                p[mode][te] = np.clip(0.5 + factor * (base[te] - 0.5), 0, 1)
        np.savez(OUT / f"scale-{split}-local.npz", **p)
        pairs = [("base", k) for k in p if k != "base"] + [
            ("peer", "person"),
            ("context", "person"),
            ("fixed", "phase"),
        ]
        for sample, frame in dict(all=dev, tied=tied, tiedfirst=first).items():
            ix = frame.index.to_numpy()
            w = weights(frame)
            for a, b in pairs:
                old = (p[a][ix] - y[ix]) ** 2
                new = (p[b][ix] - y[ix]) ** 2
                stats = score(p[b][ix], y[ix], w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(frame, w, old - new),
                    )
                )
    report = pd.DataFrame(rows)
    assert len(report) == 54 and np.isfinite(report.select_dtypes("number")).all().all()
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-9)
    report.to_csv(OUT / "scale.csv", index=False)
    print(report[report["sample"] == "all"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
