"""At sampled contact, separate enemy range, reciprocal aim and alternative targets."""

import numpy as np
import pandas as pd
from worldrelayinstant16 import OUT, fit, readout


def variants(base, second, ready, best, rivals, dist, clear, angle, killer, log, keys, clock, actor):
    t = np.arange(len(keys))
    assert rivals[t, best].all()
    other = rivals & (np.arange(10) != best[:, None])
    closest = np.where(other, np.abs(dist - dist[t, best, None]), np.inf).argmin(1)
    donor = np.where(other.any(1), closest, best)
    score = np.exp(-angle / 16)
    swapped = clear[t, best] * score[t, donor]
    competing = (clear * score * other).max(1)
    blocked = (~clear * score * other).max(1)
    focus = ready[:, -1]
    np.testing.assert_allclose(np.maximum(competing, focus), base[:, 4])
    aligned = competing >= np.exp(-15 / 16)
    print(
        "other live, matched score changed, alternative aligned, alternative stronger",
        other.any(1).sum(),
        sum(abs(swapped - focus) > 1e-6),
        aligned.sum(),
        sum(competing > focus),
    )
    burst = np.zeros(len(keys))
    for j, key in enumerate(keys):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, _, gun, kind, _ = log[lo:hi].T
        dt = tick - clock[j]
        shots = np.unique(dt[(dt <= 0) & (dt > -32) & (p == actor[j]) & (kind == 2) & (gun == 1)])
        if len(shots) and shots[-1] >= -7:
            burst[j] = 1 + np.cumprod(np.diff(shots)[::-1] <= 7).sum()
    state = np.c_[base, second, ready[:, :4]]
    rng = ready[:, 4]
    full = np.c_[state, rng, focus]
    weapon = np.c_[killer[:, 8].clip(0, 40) / 40, killer[:, 9:11]]
    return dict(
        state=state,
        range=np.c_[state, rng],
        reverse=np.c_[state, focus],
        ready=full,
        swap=np.c_[state, rng, swapped],
        access=np.c_[state, rng, clear[t, best]],
        alternative=np.c_[full, competing, aligned & (competing > focus)],
        blocked=np.c_[full, blocked, (blocked >= np.exp(-15 / 16)) & (blocked > focus)],
        other_range=np.c_[state, np.exp(-dist[t, donor] / 600), focus],
        weapon=np.c_[full, weapon],
        burst=np.c_[full, weapon, burst / 6],
    )


def run():
    d, k, delay, _, bank, _ = readout(variants)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(d)))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        splits = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            splits.append((tr, te))
        for task, y in [("return", delay <= 64), ("win", d.win.to_numpy() == (k < 5))]:
            preds = {key: fit(x, y, None, s, masks=splits) for key, x in bank.items()}
            for name, p in preds.items():
                ref = {"state": "state", "range": "state", "reverse": "state", "ready": "range", "burst": "weapon"}.get(
                    name, "ready"
                )
                loss = (p - y) ** 2
                diff = loss - (preds[ref] - y) ** 2
                lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
                call = p >= 0.5
                right = call & y
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(d),
                        events=y.sum(),
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        expected=p[call].sum(),
                        hits=right.sum(),
                        early=sum(right & (delay >= 16)) if task == "return" else np.nan,
                        false20=20 * sum(call & ~y) / len(d),
                        lead=np.median(delay[right]) if task == "return" else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "worldrelayinstant16_scores.csv")
    np.testing.assert_allclose(
        out[out.model == "ready"].brier, ref[(ref.model == "ready") & (ref.wait == 0)].brier, atol=1e-7
    )
    print(out[(out.split == "series") & (out.task == "return")].to_string(index=False))
    out.to_csv(OUT / "worldrelaydivert16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
