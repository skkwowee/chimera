"""Replay coaching pilot: near-term death without a prompt trade.
Player inputs use own movement, health, gear, recent fire, side, phase,
elapsed time and living teammate positions. Evaluate enemy kills within
three seconds with no allied kill of that opponent in the following
two seconds. Five-second labels never enter inputs or message wording.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression


def inputs(d, h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    ally = (side[:, None] == side) & ~np.eye(10, dtype=bool) & live[:, None, :]
    r, i = np.where(live & ally.any(2))

    def gap(frame):
        pos = h[r, frame, :, :3]
        return np.where(ally[r, i], np.linalg.norm(pos - pos[np.arange(len(r)), i, None], axis=-1), np.inf).min(1)

    near = gap(-1)
    growth = (near - gap(-3)) / 250
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, :, i]
    hp = x[r, i, 5] / 100
    loss = (h[r, -3, i, 5] - x[r, i, 5]) / 100
    moving = np.linalg.norm(h[r, -1, i, :2] - h[r, -2, i, :2], axis=1) / 120
    current = np.c_[
        i // 5,
        d.seconds.to_numpy()[r] / 100,
        x[r, i, 13],
        hp,
        x[r, i, 7] / 5000,
        loss,
        fire.any(1),
        fire[:, -1] > 0,
        ally[r, i].sum(1) / 4,
    ]
    space = np.c_[
        current,
        moving,
        near / 1000,
        np.exp(-near / 400),
        growth,
        moving * growth,
        moving * (near > 600),
        loss * (near > 600),
    ]
    return r, i, near, dict(basic=current, spacing=space)


def labels(r, i):
    data = np.load(OUT / "outcomes-local.npz")
    when, who = data["when"], data["who"]
    death = when[r, i]
    killer = who[r, i]
    hit = (death > 0) & (death <= 192) & (killer >= 0) & (killer // 5 != i // 5)
    reply = when[r, killer.clip(min=0)] - death
    other = who[r, killer.clip(min=0)]
    trade = (reply > 0) & (reply <= 128) & (other // 5 == i // 5) & (other != i)
    return hit & ~trade, death


def callout(gap):
    if gap >= 600:
        return "You are separated from the team. Check for support before your next peek."
    return "Check that a teammate can cover your next peek."


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, i, gap, models = inputs(d, h)
    y, delay = labels(r, i)
    use = r < n
    assert np.array_equal(use, np.arange(len(r)) < use.sum())
    frame = dev.iloc[r[use]].reset_index(drop=True).assign(slot=i[use], pos=np.arange(use.sum()))
    keys = ["series", "demo", "round", "slot"]
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for model, x in models.items():
            p = pred[model] = np.full(use.sum(), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                test = np.flatnonzero(np.isin(r, te))
                assert not train[test].any() and np.isnan(p[test]).all()
                fit = LogisticRegression(C=0.1, max_iter=300).fit(x[train], y[train])
                assert fit.n_iter_.max() < 300
                p[test] = fit.predict_proba(x[test])[:, 1]
            assert np.isfinite(p).all()
        np.savez(OUT / f"coachspace-{split}-local.npz", **pred, r=r[use], i=i[use], gap=gap[use])
        for model, p in pred.items():
            for scope, mask in dict(all=use[use], distant=gap[use] >= 600).items():
                for threshold in [0, 0.1, 0.2, 0.3]:
                    idx = (
                        frame[mask & (p >= threshold)].sort_values("seconds").drop_duplicates(keys).pos.to_numpy()
                        if threshold
                        else np.flatnonzero(mask)
                    )
                    if not len(idx):
                        continue
                    hit = y[idx]
                    lead = delay[idx][hit] / 64
                    rows.append(
                        dict(
                            split=split,
                            model=model,
                            scope=scope,
                            threshold=threshold,
                            alerts=len(idx),
                            series=frame.iloc[idx].series.nunique(),
                            hits=hit.sum(),
                            false_alerts=(~hit).sum(),
                            observed=hit.mean(),
                            forecast=p[idx].mean(),
                            brier=np.mean((p[idx] - hit) ** 2),
                            lead_median=np.median(lead) if len(lead) else np.nan,
                            lead_at_least_1s=(lead >= 1).sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "coachspace.csv", index=False)
    print(out[out.split == "maps"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
