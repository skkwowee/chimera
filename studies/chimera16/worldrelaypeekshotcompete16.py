"""Factor ordered shared damage through first-hit timing and survival."""

import numpy as np
import pandas as pd
from worldrelaypeekshotburst16 import OUT, labels, logistic, sample


def main():
    d, s, teams, pair, u, z, _, actor, _, x, clear, theta, opponents = sample(details="pairs")
    stamps = labels(d, actor, edges=True).reshape(len(d), 9, 10)
    first, second = np.sort(stamps, axis=1)[:, :2].transpose(1, 0, 2)
    first, second = first[u, actor], second[u, actor]
    dead = np.full((len(d), 10), 999)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, _, victim, _, kind, _ = log[lo:hi].T
        dt = tick - row.tick
        take = (kind == 1) & (dt > 0) & (dt <= 64) & (victim >= 0) & (victim < 10)
        np.minimum.at(dead[k], victim[take], dt[take])
    death = dead[u, actor]
    assert (first[first < 999] <= death[first < 999]).all()
    assert (second[second < 999] <= death[second < 999]).all()
    hit = first < 999
    tie = hit & (first == second)
    survive = hit & (first < death)
    ordered = (second < 999) & ~tie
    assert (ordered | tie).sum() == 39 and not (ordered & ~survive).any()
    counts = []
    for name, m in [
        ("all", hit),
        ("same_tick", tie),
        ("lethal_tick", hit & ~tie & ~survive),
        ("early_survivor", survive & ~tie & (first <= 16)),
        ("late_survivor", survive & ~tie & (first > 16)),
    ]:
        counts.append(
            dict(
                group=name,
                n=m.sum(),
                ordered=ordered[m].sum(),
                dead=(death[m] < 999).sum(),
                dead_on_second=((death == second) & ordered & m).sum(),
            )
        )
    table = pd.DataFrame(counts)
    table.to_csv(OUT / "worldrelaypeekshotcompete16_counts.csv", index=False)
    print(table.to_string(index=False))
    aim = np.exp(-theta[u, :, actor] / 15)
    access = clear[u, :, actor]
    near = np.exp(-np.linalg.norm(x[u, :, :3] - x[u, actor, None, :3], axis=2) / 600)

    def strongest(values):
        return np.sort(values * opponents, axis=1)[:, -2:]

    features = np.c_[
        np.ones(len(u)),
        z[:, 1:5],
        x[u, actor, 6] / 100,
        strongest(aim),
        strongest(access * aim),
        strongest(near),
        strongest(near * access),
        (access & opponents).sum(1),
    ]
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr[u], te[u]))

        def fit(target, condition=None, masks=masks):
            train = [(tr if condition is None else tr & condition, te) for tr, te in masks]
            return logistic(features[:, None, :], target[:, None], train)[:, 0]

        ph = fit(hit)
        ps = fit(survive, hit)
        early = first <= 16
        pe = fit(early, survive)
        risk = ph * ps
        models = dict(
            direct=fit(ordered),
            hit_gate=ph * fit(ordered, hit),
            survival=risk * fit(ordered, survive),
            timed=risk * (pe * fit(ordered, survive & early) + (1 - pe) * fit(ordered, survive & ~early)),
        )
        for model, p in models.items():
            loss = (p - ordered) ** 2
            for ref in ["direct", "hit_gate"] if model in ("survival", "timed") else ["direct"]:
                delta = loss - (models[ref] - ordered) ** 2
                boot = np.bincount(s[u], delta, minlength=size)[draws].sum(1) / np.bincount(s[u], minlength=size)[
                    draws
                ].sum(1)
                top = np.argsort(-p)[:30]
                good = top[ordered[top]]
                rows.append(
                    dict(
                        split=name,
                        model=model,
                        ref=ref,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        logloss=-np.log(np.where(ordered, p, 1 - p)).mean(),
                        expected=p.sum(),
                        forecast=p[top].mean(),
                        correct=len(good),
                        false_calls=30 - len(good),
                        coverage=len(good) / ordered.sum(),
                        median_ms=np.median(second[good]) * 1000 / 64 if len(good) else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotcompete16_scores.csv", index=False)


if __name__ == "__main__":
    main()
