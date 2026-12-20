"""Separate impending action from which side inflicts firearm damage first."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from order16 import interval, weights
from quietpeek16 import design


def labels(r, j):
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")

    def when(x):
        return np.where((x > 0) & (x <= 64), x, 65)

    incoming = when(gun[r, :, j, 0]).min(1)
    outgoing = when(gun[r, j, :, 0]).min(1)
    shot = when(np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r, j])
    np.testing.assert_array_equal(incoming, when(np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]))
    first = np.minimum(outgoing, incoming)
    action = np.minimum(first, shot)
    return dict(action=action <= 64, deal=outgoing < incoming, take=incoming < outgoing), action


def main():
    d, h, _, _ = development()
    r, j, v = design(d, h)
    c = (r < len(load_forecasts()[0])).sum()
    y, t = labels(r, j)
    f = d.iloc[r[:c]].reset_index(drop=True)
    w = weights(f)
    rows = []
    calls = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            u = a[y["action"][a]]
            for target, label in y.items():
                for key in ("base", "stop", "lag"):
                    name = target + "_" + key
                    dst = pred.setdefault(name, np.full(c, np.nan))
                    if target == "action" or key == "stop":
                        dst[b] = fit(v[key], label, a, b)
                    if target != "action":
                        cond = pred.setdefault(name + "_cond", np.full(c, np.nan))
                        cond[b] = fit(v[key], label, u, b)
                        if key != "stop":
                            dst[b] = pred["action_" + key][b] * cond[b]
                        else:
                            fact = pred.setdefault(target + "_product", np.full(c, np.nan))
                            fact[b] = pred["action_stop"][b] * cond[b]
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"quietrace-{split}-local.npz", r=r[:c], j=j[:c], **pred)

        def score(target, model, control, conditional=False, pred=pred, split=split):
            m = y["action"][:c] if conditional else np.ones(c, bool)
            frame = f[m].reset_index(drop=True)
            wt = weights(frame) if conditional else w
            p, q = [pred[target + "_" + k][m] for k in (model, control)]
            truth = y[target][:c][m]
            loss = (truth - p) ** 2
            rows.append(
                dict(
                    split=split,
                    target=target,
                    conditional=conditional,
                    model=model,
                    control=control,
                    n=len(p),
                    events=truth.sum(),
                    rate=wt @ truth,
                    mean=wt @ p,
                    brier=wt @ loss,
                    **interval(frame, wt, (truth - q) ** 2 - loss),
                )
            )

        for ctrl in ("base", "lag"):
            score("action", "stop", ctrl)
        for target in ("deal", "take"):
            for ctrl in ("base", "lag", "stop"):
                score(target, "product", ctrl)
                if ctrl != "stop":
                    score(target, "stop_cond", ctrl + "_cond", True)
        group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy() * 10 + j[:c]
        order = np.lexsort((f.seconds.to_numpy(), group))
        for k in ("base", "stop", "lag"):
            p = pred["action_" + k]
            for level in (0.1, 0.2, 0.35):
                pick = order[p[order] >= level]
                ix = pick[np.unique(group[pick], return_index=True)[1]]
                hit = ix[y["action"][ix]]
                calls.append(
                    dict(
                        split=split,
                        model=k,
                        level=level,
                        eligible=np.unique(group).size,
                        calls=len(ix),
                        hits=len(hit),
                        false=len(ix) - len(hit),
                        mean=p[ix].mean(),
                        precision=len(hit) / len(ix),
                        lead=np.median(t[hit]) / 64,
                        lead32=(t[hit] >= 32).sum(),
                        deal=y["deal"][ix].sum(),
                        take=y["take"][ix].sum(),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "quietrace.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "quietracecalls.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
