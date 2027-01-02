"""Nested top-pair calibration at +16, with pre-call and intervening activity audits."""

import numpy as np
import pandas as pd
from worldrelayopentraderclock16 import OUT, choice, collapse, data
from worldrelayopentraderrace16 import logistic


def main():
    d, z, first, lag, t, u, w = data(16, details=True)
    target = collapse(first)
    n = len(d)
    row = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    hit = np.zeros_like(target)
    active = np.zeros_like(target)
    gap = np.zeros(n, bool)
    for j, (key, stamp) in enumerate(zip(d.kill_row, t)):
        a, b = np.searchsorted(e[:, 0], [key, key + 1])
        _, tick, src, dst, gun, kind, hp = e[a:b].T
        past = (tick > stamp - 48) & (tick <= stamp + 16) & (gun == 1)
        damage = (kind == 0) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        gap[j] = (damage & (tick > stamp + 16) & (tick <= stamp + 32)).any()
        prior = past & damage
        hit[j] = collapse(np.isin(10 * u[j] + w[j], 10 * src[prior] + dst[prior])[None])[0]
        ids = np.r_[src[past & (kind == 2)], dst[prior]]
        active[j] = collapse(np.isin(u[j], ids)[None])[0] | hit[j]
    draws = np.random.default_rng(16)
    out = []
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()

    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        score = np.zeros(n)
        calibrated = np.zeros(n)
        contextual = np.zeros(n)
        pred = np.zeros(n, int)
        for tr, te in masks:
            group = s % 3
            nested = [(tr & (group != g), tr & (group == g)) for g in np.unique(group[tr])] + [(tr, ~tr)]
            assert all(not np.intersect1d(s[a], s[b]).size for a, b in nested)
            p = collapse(choice(z, first, nested))
            best = p.argmax(1)
            confidence = p.max(1).clip(1e-8, 1 - 1e-8)
            correct = target[row, best]
            feat = np.c_[np.ones(n), np.log(confidence / (1 - confidence))]
            calibrated[te] = logistic(feat[:, None, :], correct[:, None], [(tr, np.ones(n, bool))])[te, 0]
            extended = np.c_[
                feat, active[row, best], hit[row, best], active[row, best] * feat[:, 1], hit[row, best] * feat[:, 1]
            ]
            contextual[te] = logistic(extended[:, None, :], correct[:, None], [(tr, np.ones(n, bool))])[te, 0]
            score[te] = confidence[te]
            pred[te] = best[te]
        good = target[row, pred]
        recent = hit[row, pred]
        busy = active[row, pred]
        raw_loss = (score - good) ** 2
        sample = draws.integers(s.max() + 1, size=(3000, s.max() + 1))
        for model, prob in dict(raw=score, calibrated=calibrated, contextual=contextual).items():
            loss = (prob - good) ** 2
            boot = np.bincount(s, loss - raw_loss)[sample].sum(1) / np.bincount(s)[sample].sum(1)
            for scope, m in dict(all=np.ones(n, bool), recent=recent, active_only=busy & ~recent, quiet=~busy).items():
                top = np.flatnonzero(m)[np.argsort(-prob[m])[:100]]
                same = top[good[top]]
                out.append(
                    dict(
                        split=name,
                        model=model,
                        scope=scope,
                        n=m.sum(),
                        brier=loss[m].mean(),
                        lo=np.quantile(boot, 0.025) if scope == "all" else None,
                        hi=np.quantile(boot, 0.975) if scope == "all" else None,
                        alerts=len(top),
                        expected=prob[top].sum(),
                        correct=len(same),
                        quiet=(~busy[top]).sum(),
                        quiet_hits=(~busy[same]).sum(),
                        prior_pair_hits=recent[same].sum(),
                        no_intervening_hits=(~gap[same]).sum(),
                        median_ms=np.median(lag[same]) * 1000 / 64 if len(same) else None,
                    )
                )
    table = pd.DataFrame(out)
    print(table[(table.scope == "all") | (table.split == "series")].round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentradercalibration16_scores.csv", index=False)


if __name__ == "__main__":
    main()
