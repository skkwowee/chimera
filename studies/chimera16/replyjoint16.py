"""Model second losses and trades together given each possible first kill."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from replychain16 import design as links
from replyedge16 import J, labels
from replysupport16 import design as support
from sklearn.linear_model import LogisticRegression


def targets(h):
    first, trade = labels(h[:, -1, :, 5] > 0)
    when = np.load(OUT / "outcomes-local.npz")["when"]
    r, e = np.where(first[:, :50])
    side = J[e] // 5
    lag = when[r] - when[r, J[e], None]
    extra = ((np.arange(10) // 5 == side[:, None]) & (lag > 0) & (lag <= 128)).any(1)
    cls = np.zeros(len(h), int)
    cls[r] = 1 + 4 * side + extra.astype(int) + 2 * trade[r, e]
    return first, cls


def design(d, h):
    a, v, z = support(d, h)
    lookup = np.full((len(h), 10), -1, int)
    lookup[a, v] = np.arange(len(a))
    r, e, can, x = links(h)
    idx = lookup[r, J[e]]
    np.testing.assert_array_equal(idx >= 0, can)
    r, e, idx = r[can], e[can], idx[can]

    def both(t, u):
        return np.c_[z[t][idx], x[u][can, 2:]].astype("f")

    return (
        r,
        e,
        dict(
            base=both("gear", "base"),
            full=both("full", "exact"),
            victim=both("peer", "exact"),
            killer=both("full", "matched"),
            static=both("full", "static"),
        ),
    )


def product(a, b):
    return np.c_[(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    first, cls = targets(h)
    truth = np.eye(9)[cls]
    state = context(d, h)[0]
    r, e, x = design(d, h)
    active = first[r, e]
    local = (cls - 1) % 4
    sample = np.flatnonzero(active & (r < n))
    assert len(sample) == 2003
    rows = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"replyduel-{split}-local.npz")["duel"]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        possible = (r < n).sum()
        pred = {k: np.full((possible, 4), np.nan) for k in [*x, "binary"]}
        value = np.full((n, 9), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            train = active & np.isin(r, tr)
            test = np.flatnonzero(np.isin(r, te))
            assert not train[test].any()
            for key, z in x.items():
                model = LogisticRegression(C=0.25, max_iter=500).fit(z[train], local[r[train]])
                pred[key][test] = model.predict_proba(z[test])
            pars = []
            for bit in (1, 2):
                model = LogisticRegression(C=0.25, max_iter=500).fit(x["full"][train], (local[r[train]] & bit) > 0)
                pars.append(model.predict_proba(x["full"][test])[:, 1])
            pred["binary"][test] = product(*pars)
            val = LogisticRegression(C=0.25, max_iter=400).fit(np.c_[state[tr], truth[tr]], d.win.to_numpy()[tr])
            for j in range(9):
                value[te, j] = val.predict_proba(np.c_[state[te], np.tile(np.eye(9)[j], (len(te), 1))])[:, 1]
        p = pred["full"]
        pred["independent"] = product(p[:, 1] + p[:, 3], p[:, 2] + p[:, 3])
        for cols in ([1, 3], [2, 3]):
            np.testing.assert_allclose(p[:, cols].sum(1), pred["independent"][:, cols].sum(1))
        event = {}
        rr, ee = r[:possible], e[:possible]
        for key, z in pred.items():
            np.testing.assert_allclose(z.sum(1), 1)
            result = np.zeros((n, 9))
            result[:, 0] = q[:, -1]
            for side in (0, 1):
                # A lone victim has neither a teammate to lose nor an eligible responder.
                start = 1 + side * 4
                result[:, start] = q[:, np.flatnonzero(side == J // 5)].sum(1)
                use = J[ee] // 5 == side
                for j in (1, 2, 3):
                    add = np.bincount(rr[use], weights=q[rr[use], ee[use]] * z[use, j], minlength=n)
                    result[:, start + j] = add
                    result[:, start] -= add
            np.testing.assert_allclose(result.sum(1), 1, atol=1e-6)
            assert result.min() > -1e-7
            event[key] = result
        standalone = {k: (z * value).sum(1) for k, z in event.items()}
        win = {k: np.clip(base + 0.5 * (v - standalone["base"]), 0, 1) for k, v in standalone.items()}
        for task, f, y, ps in [
            ("pair_known", dev.iloc[r[sample]], np.eye(4)[local[r[sample]]], {k: v[sample] for k, v in pred.items()}),
            ("sequence", dev, truth[:n], event),
            ("both", dev, truth[:n, [4, 8]].sum(1), {k: v[:, [4, 8]].sum(1) for k, v in event.items()}),
            ("standalone", dev, dev.win.to_numpy(), standalone),
            ("win", dev, dev.win.to_numpy(), win),
        ]:
            w = weights(f)
            for k, p in ps.items():
                if k == "full":
                    continue
                u = (p - y) ** 2
                v = (ps["full"] - y) ** 2
                if u.ndim == 2:
                    u, v = u.sum(1), v.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=k,
                        windows=len(y),
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(ps["full"], y, w)["ece"] if y.ndim == 1 else np.nan,
                        **interval(f, w, u - v),
                    )
                )
        np.savez(OUT / f"replyjoint-{split}-local.npz", value=value, **event)
    pd.DataFrame(rows).to_csv(OUT / "replyjoint.csv", index=False)


if __name__ == "__main__":
    main()
