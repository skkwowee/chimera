"""Spectator estimates of whether slow CTs will approach their farther site.

The destination depends only on the CT at cutoff. To isolate which
person has a cue, pool each cue among all living CTs then assign the
current, old or rotated cue vector to each. Compare with team geometry
and with the hidden enemy's actual spatial distribution. These are
models for replay analysis, never assertions of hearing or seeing.
"""

import numpy as np
import pandas as pd
from gapvoice16 import steps
from rotatehelp16 import OUT, design, development, folds, load_forecasts, setup, transfer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def cues(d, h):
    r, j, target, y, bank, _, _, chosen = design(d, h)
    a, g = np.unique(r, return_inverse=True)
    live = h[a, -1, :, 5] > 0
    x = h[a, -1, :, :3]
    proximity = np.exp(-np.linalg.norm(x[:, 5:, None] - x[:, None, :5], axis=3) / 800) * live[:, None, :5]
    with np.load(OUT / "radargrid-local.npz") as z:
        dist = z["dist"][a, :, -1, :, 0]
    urgency = np.exp(-dist[g, target] / 950) * live[g]
    with np.load(OUT / "pastview-local.npz") as z:
        sight = z["possible"][a, -4:, 5:, :5]
        flash = z["flash"][a, -4:, 5:]
        smoke = z["smoke"][a, -4:, 5:, :5] & z["view"][a, -4:, 5:, :5]
    msg = np.load(OUT / "demosound-local.npz")["events"][a, -4:, :, 1]
    stride = steps(h, a, msg)[:, :, :5, 5:].transpose(0, 1, 3, 2)
    shots = np.load(OUT / "fireclock-local.npz")["counts"][a, :, :5]

    def cue(sl):
        step = (stride[:, sl] > 0).any(1)
        seen = sight[:, sl].any(1) & live[:, None, :5]
        muted = smoke[:, sl].any(1) & live[:, None, :5]
        blind = flash[:, sl].max(1) > 0
        fire = proximity * shots[:, sl].any(1)[:, None]
        return np.stack([step.sum(2), fire.sum(2), seen.sum(2), blind, muted.sum(2)], axis=-1) * live[:, 5:, None]

    now, old = cue(slice(-2, None)), cue(slice(None, -2))
    k = j - 5
    peer = peer_index(live)[g, j] - 5
    base = bank["motion"]
    total = np.c_[base, now.sum(1)[g], old.sum(1)[g]]
    true = now[g, k]
    assigned = np.c_[total, true]
    pos = urgency[:, :5]
    near = proximity[g, k]
    state = np.c_[base, pos.max(1), pos.sum(1), near.max(1), near.sum(1), live[g, :5].sum(1)]
    far = (now[g] * urgency[:, 5:, None]).sum(1)
    forms = dict(
        motion=base,
        squad=total,
        actual=assigned,
        wrong=np.c_[total, now[g, peer]],
        prior=np.c_[total, old[g, k]],
        no_steps=np.c_[total, true[:, 1:]],
        no_shots=np.c_[total, true[:, [0, 2, 3, 4]]],
        no_sight=np.c_[total, true[:, [0, 1, 3, 4]]],
        no_utility=np.c_[total, true[:, :3]],
        linked=np.c_[assigned, far],
        enemy=state,
        combined=np.c_[state, assigned[:, base.shape[1] :], far],
    )
    return r, j, target, y, forms, chosen


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, j, target, y, forms, chosen = cues(d, h)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        pred = {k: np.full(len(r), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for key, x in forms.items():
                sc = StandardScaler().fit(x[a])
                fit = LogisticRegression(C=0.03, solver="newton-cholesky", max_iter=100).fit(sc.transform(x[a]), y[a])
                assert fit.n_iter_.max() < 100 and np.isnan(pred[key][b]).all()
                pred[key][b] = fit.predict_proba(sc.transform(x[b]))[:, 1]
        assert all(np.array_equal(np.isfinite(v), use) for v in pred.values())
        with np.load(OUT / f"rotatehelp-{split}-local.npz") as z:
            np.testing.assert_allclose(z["motion"], pred["motion"][use], atol=1e-8)
        np.savez_compressed(
            OUT / f"rotatesense-{split}-local.npz",
            r=r[use],
            j=j[use],
            target=target[use],
            y=y[use],
            **{k: v[use] for k, v in pred.items()},
        )
        for scope, ok in dict(
            all=use,
            favored=use & (target == chosen),
            other=use & (target != chosen),
            no_nuke=use & (d["map"].to_numpy()[r] != "nuke"),
        ).items():
            diff = setup(d, r[ok])
            loss = {k: (p[ok] - y[ok]) ** 2 for k, p in pred.items()}
            for k, p in pred.items():
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=ok.sum(),
                    events=y[ok].sum(),
                    rate=y[ok].mean(),
                    forecast=p[ok].mean(),
                    brier=loss[k].mean(),
                )
                for ref in ["motion", "squad", "wrong", "prior", "actual", "enemy"]:
                    row.update({ref + "_" + a: v for a, v in diff(loss[ref] - loss[k]).items()})
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rotatesense.csv", index=False)
    print(
        out.query("scope=='all' and model in ('motion','squad','actual','combined')")
        .iloc[:, :16]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
