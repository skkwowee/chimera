"""Development-only spectator forecasts immediately after firearm damage.
Use alltrain16 then allseverity16. Labels include subsequent tied injuries,
with strict ordering for races. Never use the future to select survivors.
"""

import numpy as np
import pandas as pd
from allgate16 import context
from allrank16 import inputs
from allspace16 import extract
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit


def dataset():
    d = development()[0]
    r, ev, k, start, rev, lag, keep, y, models = extract(d, "alltrain")
    z = dict(np.load(OUT / "alltrain-local.npz"))
    j, i = z["j"][ev], z["i"][ev]
    sev = np.load(OUT / "allseverity-local.npy")[ev]
    alive = sev[:, 0] > 0
    back = z["reply"][ev, j]
    again = z["incoming"][ev, j]
    duel = np.minimum(back, again)
    loss = np.minimum.reduceat(z["incoming"][ev[rev], k], start)
    ally = np.maximum.reduceat(y, start)
    labels = dict(
        continuation=duel < 33,
        return_first=back < again,
        ally=ally,
        ally_before_duel=ally & (lag < duel),
        switch_first=(loss < lag) & (loss < duel),
    )
    state, _ = context(ev, k, rev, "alltrain")
    base = np.c_[state, np.maximum.reduceat(models["sequence"], start, axis=0)]
    impact = np.c_[base, alive, sev]
    aim = []
    for t in [0, 1]:
        for a, b in [(j, i), (i, j)]:
            src = z["pose"][ev, t, a]
            aim.append(inputs(src, z["pose"][ev, t, b], src)[2][:, 2:])
    xs = dict(
        previous=base,
        impact=impact,
        current=np.column_stack([impact, *aim[:2]]),
        old=np.column_stack([impact, *aim[2:]]),
        aim=np.column_stack([impact, *aim]),
    )
    return d, r, ev, keep, labels, xs, alive, (duel, back, lag, loss)


def main():
    d, r, ev, keep, labels, xs, alive, (duel, back, lag, loss) = dataset()
    scored = r < len(load_forecasts()[0])
    use = keep & scored
    assert use.sum() == 4434 and labels["ally"][use].sum() == 176
    frame = d.iloc[r[use]]
    group = pd.factorize(frame.series)[0]
    boot = np.random.default_rng(16).multinomial(
        (group.max() + 1), np.ones(group.max() + 1) / (group.max() + 1), size=5000
    )
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            for name, target in labels.items():
                for key, x in xs.items():
                    p = pred.setdefault(name + "_" + key, np.full(len(ev), np.nan))
                    assert np.isnan(p[b]).all()
                    p[b] = fit(x, target, a, b)
        for name, target in labels.items():
            for subset, m in dict(all=use, survived=use & alive, lethal=use & ~alive).items():
                ref = (pred[name + "_impact"][m] - target[m]) ** 2
                g = group[m[use]]
                for key in xs:
                    p = pred[name + "_" + key][m]
                    assert np.isfinite(p).all()
                    err = (p - target[m]) ** 2
                    diff = ref - err
                    samples = (boot @ np.bincount(g, diff, minlength=boot.shape[1])) / (
                        boot @ np.bincount(g, minlength=boot.shape[1])
                    )
                    lo, hi = np.quantile(samples, [0.025, 0.975])
                    call = p >= 0.4
                    hit = call & target[m]
                    delay = dict(
                        continuation=duel, return_first=back, ally=lag, ally_before_duel=lag, switch_first=loss
                    )[name][m][hit]
                    rows.append(
                        dict(
                            split=split,
                            target=name,
                            subset=subset,
                            model=key,
                            n=len(p),
                            events=int(target[m].sum()),
                            rate=target[m].mean(),
                            mean=p.mean(),
                            brier=err.mean(),
                            gain=diff.mean(),
                            low=lo,
                            high=hi,
                            calls40=int(call.sum()),
                            correct40=int(hit.sum()),
                            mean40=p[call].mean() if call.any() else np.nan,
                            lead_ms40=np.median(delay) * 1000 / 64 if len(delay) else np.nan,
                        )
                    )
        np.savez(
            OUT / f"allcompete-{split}-local.npz",
            ev=ev[scored],
            keep=keep[scored],
            **{s: p[scored] for s, p in pred.items()},
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "allcompete.csv", index=False)
    print(df.query("split=='maps' and subset=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
