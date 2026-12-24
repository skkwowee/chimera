"""Test role transfer and changes of C4 holder at the next scheduled snapshot."""

import numpy as np
import pandas as pd
from worldguard16 import OUT, compare, development, expit, fit, prepare


def follow(g, delay, held, shared):
    u, slot, mark, _, _ = shared
    d = development()[0]
    ids = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    with np.load(OUT / "deltarole-local.npz") as f:
        nine = (f["x"][:, -1, :, 5] > 0).sum(1) == 9
        ix = pd.Index(ids[f["r"][nine]]).get_indexer(g)
        assert (ix >= 0).all()
        r = f["r"][nine][ix]
        horizon = 320 - f["lag"][nine][ix]
        end = f["remaining"][nine][ix]
        np.testing.assert_array_equal(f["x"][nine][ix, -1, :, 15].any(1), held)
    with np.load(OUT / "commitgrid-local.npz") as f:
        loc = pd.Index(f["r"]).get_indexer(r)
        assert (loc >= 0).all()
        after = f["after"][loc]
    keep = (after >= 0) & (end > horizon) & (delay > horizon)
    np.testing.assert_array_equal(ids[after[keep]], g[keep])
    np.testing.assert_array_equal(d.seconds.to_numpy()[after[keep]] - d.seconds.to_numpy()[r[keep]], 5)
    with np.load(OUT / "pressgrid-local.npz") as f:
        next_holder = f["carrier"][after.clip(min=0)] & keep[:, None]
        alive = f["live"][after.clip(min=0)]
    assert not (next_holder & ~alive).any() and (next_holder.sum(1) <= 1).all()
    same = np.zeros(len(g), bool)
    same[u[mark]] = next_holder[u[mark], slot[mark]]
    different = next_holder.any(1) & ~same
    missing = ~next_holder.any(1)
    ok = held & keep
    print(
        "scheduled",
        horizon.min(),
        horizon.max(),
        ok.sum(),
        "same, different, absent",
        same[ok].sum(),
        different[ok].sum(),
        missing[ok].sum(),
        flush=True,
    )
    return horizon, ok, ~same, different


def main():
    meta, g, folds, designs, delay, death, held, win, shared = prepare()
    u, slot, mark, times, pool = shared
    horizon, ok, change, different = follow(g, delay, held, shared)
    n = len(g)
    print("different after death", (different & ok & (death <= horizon)).sum(), flush=True)
    rows = []
    counts = []
    for split, (tr, test) in folds.items():
        fold = test.argmax(0)
        for lag in [128, 320, 640, 0]:
            limit = horizon if not lag else np.full(n, lag)
            label = times <= limit[u]
            truth = death <= limit
            eligible = held & test.any(0)
            risks = {}
            flags = dict(
                pooled=np.ones(len(u), bool),
                marked=np.ones(len(u), bool),
                other=~mark,
                attack=(slot < 5) & ~mark,
                defend=slot >= 5,
                carrier=mark,
                wrong=np.ones(len(u), bool),
            )
            for name, sel in flags.items():
                x = pool["wrong" if name == "wrong" else "swing"]
                if name != "marked":
                    x = np.delete(x, -2, axis=1)
                if not lag:
                    x = np.c_[x, horizon[u] / 320]
                w = fit(
                    x[sel], label[sel] * 0.998 + 0.001, np.arange(sel.sum()), tr[:, u[sel]].astype(float), True, pen=40
                )
                p = np.zeros(n)
                p[u[mark]] = expit((w[fold[u[mark]]] * x[mark]).sum(1))
                risks[name] = p
            tests = [("pooled", key) for key in risks if key != "pooled"] + [("other", "carrier"), ("attack", "defend")]
            scores = {k: ((p - truth) ** 2)[:, None] for k, p in risks.items()}
            compare(rows, meta, g, eligible, lag, "carrier", split, scores, tests, ["death"])
            for name, p in risks.items():
                ix = np.flatnonzero(eligible)
                top = ix[np.argsort(-p[ix], kind="stable")[:50]]
                counts.append(
                    dict(
                        split=split,
                        lag=lag,
                        model=name,
                        n=len(ix),
                        actual=truth[ix].sum(),
                        expected=p[ix].sum(),
                        actual50=truth[top].sum(),
                        expected50=p[top].sum(),
                    )
                )
            if lag == 320:
                wctx = designs["route"][:, :-14]

                def estimate(x, tr=tr, fold=fold):
                    w = fit(x, win * 0.998 + 0.001, np.arange(n), (tr & held).astype(float), True, pen=20)
                    return w[fold]

                direct = expit((estimate(wctx) * wctx).sum(1))
                co = estimate(np.c_[wctx, truth])
                base = (wctx * co[:, :-1]).sum(1)
                effect = expit(base + co[:, -1]) - expit(base)
                prior = ((tr.astype(float) @ (held & truth)) / (tr.astype(float) @ held))[fold]
                estimates = dict(direct=direct, prior=expit(base) + prior * effect)
                estimates.update({k: expit(base) + a * effect for k, a in risks.items()})
                errors = {k: ((a - win) ** 2)[:, None] for k, a in estimates.items()}
                compare(
                    rows,
                    meta,
                    g,
                    eligible,
                    lag,
                    "winner",
                    split,
                    errors,
                    [(k, j) for k in ["defend", "pooled"] for j in ["direct", "prior", "wrong"]],
                    ["win"],
                )
            if lag:
                continue
            # Conditional replay diagnostic on continuing preplant snapshots.
            assert not (truth & ok & ~change).any()
            print(
                split,
                "death, changed alive",
                truth[ok & eligible].sum(),
                (change & ~truth & ok & eligible).sum(),
                flush=True,
            )
            # Apply the all-round death model, then conditional change for surviving holders.
            z = np.c_[designs["state"], horizon / 320]

            def binary(mask, z=z, fold=fold, tr=tr):
                w = fit(z, change * 0.998 + 0.001, np.arange(n), (tr & mask).astype(float), True, pen=40)
                return expit((w[fold] * z).sum(1))

            survive = binary(ok & ~truth)
            models = {"direct": binary(ok)}
            same_inputs = np.zeros((n, pool["swing"].shape[1]))
            same_inputs[held] = np.c_[np.delete(pool["swing"][mark], -2, axis=1), horizon[held] / 320]
            models["matched"] = binary(ok, z=same_inputs)
            for key in ["pooled", "wrong", "carrier", "other", "defend"]:
                models[key] = risks[key] + (1 - risks[key]) * survive
            err = {k: ((a - change) ** 2)[:, None] for k, a in models.items()}
            compare(
                rows,
                meta,
                g,
                ok & eligible,
                0,
                "continuing",
                split,
                err,
                [("pooled", k) for k in models if k != "pooled"],
                ["not_same"],
            )
    for key, table in [("scores", rows), ("counts", counts)]:
        pd.DataFrame(table).to_csv(OUT / f"worldtransfer16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
