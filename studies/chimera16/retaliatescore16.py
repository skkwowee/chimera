"""Test historical replies with the same shooter, victim and helper, including later deaths."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(d, h, burst=False):
    cache = np.load(OUT / "retaliate-local.npz")
    event = cache["event"]
    r, j = np.where((event[..., 0] > 0) & (event[..., 3] > 0) & (event[..., 5] == 0))
    age, i, prev, left, head, _ = event[r, j].T
    ans = cache["answer"][r, j]
    side = np.where(j < 5, 1.0, -1.0)
    row = np.arange(len(r))
    # Last snapshot strictly before impact, followed by the next half-second boundary.
    t = 16 - age // 32 - 1
    assert ((16 - t) * 32 > age).all()
    alive = h[r, t, :, 5] > 0
    assert alive[row, i].all() and alive[row, j].all()
    ally = alive & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    peer = peer_index(alive)[row, j]
    vis = np.load(OUT / "pastview-local.npz")
    view = vis["possible"]
    seen = view[r, t - 8, j, i]
    later = view[r, t - 7, j, i]
    smoke = vis["smoke"][r, t - 8, j, i]
    flash = vis["flash"][r, t - 8, j] > 0
    support = (ally & view[r, t - 8, :, i]).any(1)
    x = h[r, -1]
    dist = np.linalg.norm(h[r, t, i, :3] - h[r, t, j, :3], axis=1)

    def pack(*fields):
        z = np.zeros((len(d), len(fields)))
        np.add.at(z, r, np.column_stack(fields) * side[:, None])
        return z

    def timing(slot, k):
        fire, hit, other = ans[row, slot, k : k + 3].T
        return pack(fire > 0, hit > 0, other > 0, fire > 6, hit > 6)

    def helper(k):
        return pack(*[(ally & (ans[:, :, a] > 0)).any(1) for a in range(k, k + 3)])

    a = ans[row, j]
    quiet = (a[:, 3] == 0) & (a[:, 6] == 0)
    late = (a[:, 0] > 6) & quiet
    hit = a[:, 1] > 0
    state, pre = features(d, h)
    base = np.c_[
        state["clock_linear"],
        pack(
            np.ones(len(j)),
            age / 96,
            (prev - left) / 100,
            left / 100,
            head,
            x[row, j, 5] > 0,
            x[row, i, 5] > 0,
            np.exp(-dist / 800),
            seen,
            later,
            smoke,
            flash,
            support,
            a[:, 6],
            a[:, 7],
        ),
    ]
    common = np.c_[base, timing(j, 3), helper(3)]
    if burst:
        first, count, due, strict, follows = np.load(OUT / "burstpath-local.npy")[r, j].T
        np.testing.assert_array_equal(first, a[:, 0])
        any_hit = hit | (a[:, 2] > 0)
        earliest = np.where(a[:, 1:3] > 0, a[:, 1:3], 33).min(1)
        context = np.c_[common, pack(count / 5, due > 0, strict), helper(0)]
        control = np.c_[context, pack(any_hit, any_hit & (earliest > 6))]
        models = dict(
            base=context,
            common=control,
            target=np.c_[control, pack(hit)],
            target_peer=np.c_[control, pack((peer != j) & (ans[row, peer, 1] > 0))],
            target_with_peer=np.c_[control, pack((peer != j) & hit)],
            cadence=np.c_[control, pack(follows)],
            fresh=np.c_[control, pack((first > 6) & quiet)],
            uninterrupted=np.c_[control, pack(hit & (follows > 0))],
            outside=np.c_[control, pack(hit & (follows == 0))],
            restart=np.c_[control, pack(hit & quiet & (first > 6))],
        )
        return models, pre, np.bincount(r, minlength=len(d)) > 0
    models = dict(
        base=base,
        common=common,
        actual=np.c_[common, timing(j, 0)],
        peer=np.c_[common, timing(peer, 0)],
        support=np.c_[common, helper(0)],
        joint=np.c_[common, timing(j, 0), helper(0)],
        fire=np.c_[common, pack(a[:, 0] > 0)],
        new=np.c_[common, pack(late)],
        ongoing=np.c_[common, pack((a[:, 0] > 0) & ~quiet)],
        same=np.c_[common, pack(hit)],
        same_early=np.c_[common, pack(hit & (a[:, 1] <= 6))],
        same_late=np.c_[common, pack(a[:, 1] > 6)],
        same_quiet=np.c_[common, pack(hit & quiet)],
        same_peer=np.c_[common, pack(ans[row, peer, 1] > 0)],
        other=np.c_[common, pack(a[:, 2] > 0)],
        hidden=np.c_[common, pack(late & ~seen & ~later)],
    )
    return models, pre, np.bincount(r, minlength=len(d)) > 0


def main(burst=False):
    d, h, _, _ = development()
    models, pre, event = design(d, h, burst)
    evaluate(d, models, pre, event, "burstscore.csv" if burst else "retaliatescore.csv")


def evaluate(d, models, pre, event, filename, sensitivity=False):
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    use = pre[:n] & event[:n]
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        p = {k: np.zeros(n) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[use[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, v in models.items():
                p[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(v[tr], y[tr]).predict_proba(v[te])[:, 1]
        for k, v in p.items():
            if k == "base":
                continue
            ctrl = "base" if k == "common" else "common"
            assert (v[use] > 0).all()
            q = (ref + 0.5 * (v - p[ctrl])).clip(0, 1)
            np.testing.assert_array_equal(q[~use], ref[~use])
            loss = (q - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            extra = {}
            if sensitivity:
                series = pd.factorize(dev.series)[0]
                total = np.bincount(series, weights=w * gain)
                weight = np.bincount(series, weights=w)
                assert len(total) == 16
                for m in (1, 2):
                    keep = np.argsort(total)[:-m]
                    extra[f"omit_best_{m}"] = total[keep].sum() / weight[keep].sum()
                extra["median_series"] = np.median(total / weight)
            rows.append(
                dict(
                    split=split,
                    model=k,
                    control=ctrl,
                    windows=use.sum(),
                    brier=w @ loss,
                    ece=score(q, y[:n], w)["ece"],
                    subset=w @ gain / w[use].sum(),
                    **interval(dev, w, gain),
                    **extra,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / filename, index=False)


if __name__ == "__main__":
    import sys

    main("--burst" in sys.argv)
