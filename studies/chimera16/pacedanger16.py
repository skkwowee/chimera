"""Nested one-second movement scores for predicting potential exposure and firearm damage."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts, windows
from order16 import interval, weights
from paceall16 import inputs, outcomes
from pacebridge16 import nested
from pacethreat16 import context
from social16 import peer_index
from value16 import future


def targets(d, h, r, j, ok):
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    attack = (gun > 0) & (gun <= 64)
    enemy = np.arange(10) // 5 != j[:, None] // 5
    sight = np.load(OUT / "pastview-local.npz")["possible"]
    seen = (sight[r, -1, :, j] & enemy).any(1)
    nxt = future(windows(d, h)[0])[5][r[ok]]
    assert (nxt >= 0).all() and (h[nxt, 8, j[ok], 5] > 0).all()
    visible = np.zeros(len(j), bool)
    visible[ok] = (sight[nxt, 0, :, j[ok]] & enemy[ok] & (h[nxt, 8, :, 5] > 0)).any(1)
    hurt = attack[r, :, j].any(1)
    dealt = attack[r, j].any(1)
    allrows = np.ones(len(r), bool)
    return dict(
        gun=(allrows, np.c_[hurt, dealt]), hidden=(~seen, np.c_[hurt, dealt]), sight=(ok & ~seen, visible[:, None])
    )


def main(repaired=False):
    source = "paceprior" if repaired else "paceall"
    report = "pacedangerprior" if repaired else "pacedanger"
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    f = d.iloc[ix].reset_index(drop=True)
    live = h[ix, -1, :, 5] > 0
    i, j = np.where(live)
    r = ix[i]
    scored = r < n
    ok, y = outcomes(d, h, r, j)
    x, specs = inputs(d, h, r, j, "poseprior" if repaired else "finepose")
    targets_by_name = targets(d, h, r, j, ok)
    threat = context(d, h, r, j)
    peer = peer_index(live)[i, j]
    motion = x[:, specs["total8"]]
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"{source}-{split}-local.npz") as cache:
            check = {key: cache[key] for key in ("base", "fine", "total8", "exposure")}
            np.testing.assert_array_equal(cache["r"], r[scored])
            np.testing.assert_array_equal(cache["j"], j[scored])
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            p = nested(f, i, j, x, specs, ok, y, a, b, check)["total8"]
            forward = threat["forward"]
            extra = forward[:, threat["state"].shape[1] :]
            blocks = dict(
                state=threat["state"],
                motion=motion,
                path=extra,
                reverse=threat["reverse"][:, threat["state"].shape[1] :],
            )
            for key, slot in [("pace", j), ("wrong", peer)]:
                v = p[i, slot]
                blocks[key] = np.c_[v, v[:, 0, None] * extra, v[:, 1, None] * extra]
            z = np.column_stack(list(blocks.values())).astype(float)
            indices = {}
            start = 0
            for key, v in blocks.items():
                indices[key] = np.arange(start, start + v.shape[1])
                start += v.shape[1]
            common = ["state", "motion"]
            designs = dict(
                state=["state"],
                move=common,
                path=common + ["path"],
                reverse=common + ["reverse"],
                pace=common + ["path", "pace"],
                wrong=common + ["path", "wrong"],
            )
            ta = np.isin(i, a)
            test = np.flatnonzero(np.isin(i, b))
            for task, (eligible, truth) in targets_by_name.items():
                train = np.flatnonzero(ta & eligible)
                center = z[train].mean(0)
                scale = z[train].std(0).clip(min=0.01)
                u = (z[train] - center) / scale
                v = (z[test] - center) / scale
                avg = truth[train].mean(0)
                gram = u.T @ u + 100 * np.eye(u.shape[1])
                rhs = u.T @ (truth[train] - avg)
                for key, parts in designs.items():
                    k = np.concatenate([indices[t] for t in parts])
                    dst = pred.setdefault(task + "_" + key, np.full((scored.sum(), len(avg)), np.nan))
                    assert np.isnan(dst[test]).all()
                    dst[test] = np.clip(avg + v[:, k] @ np.linalg.solve(gram[np.ix_(k, k)], rhs[k]), 0, 1)
        assert all(np.isfinite(t).all() for t in pred.values())
        np.savez(OUT / f"{report}-{split}-local.npz", r=r[scored], j=j[scored], **pred)
        for task, (eligible, truth) in targets_by_name.items():
            take = np.flatnonzero(scored & eligible)
            dev = d.iloc[r[take]].reset_index(drop=True)
            w = weights(dev)
            for t, name in enumerate(["visible"] if task == "sight" else ["hurt", "dealt"]):
                target = truth[take, t]
                for key, ctrl in [
                    ("move", "state"),
                    ("path", "move"),
                    ("path", "reverse"),
                    ("pace", "path"),
                    ("pace", "wrong"),
                ]:
                    p, q = [pred[task + "_" + k][take, t] for k in (key, ctrl)]
                    loss = (target - p) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scope=task,
                            target=name,
                            model=key,
                            control=ctrl,
                            n=len(take),
                            events=target.sum(),
                            rate=w @ target,
                            mean=w @ p,
                            brier=w @ loss,
                            **interval(dev, w, (target - q) ** 2 - loss),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{report}.csv", index=False)
    print(out.query("split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
