"""Fixed pre-opening clocks. No eligibility based on subsequent exposure."""

from functools import partial

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteeuclaseaixopening16 import OUT, audit, compare, fit, folds, main, rounds
from crocoiteeuclasequiverally16 import next_damage


def detail(
    b,
    d,
    index,
    a,
    i,
    j,
    r,
    t,
    h,
    v,
    seen,
    features,
    core,
    near,
    speed,
    targets,
    earliest,
    review=None,
    competition=None,
    pose_features=None,
    team_features=None,
):
    times = np.stack([next_damage(a, i, np.full_like(j, s), j) for s in range(10)], 1)
    hit = times.min(1)[h]
    when = np.where(seen.any(1), seen.argmax(1) * 8, 9999)
    ordered = (times[h, v] == hit) & (hit <= 128) & (when < hit) & targets["other"][h]
    assert ordered.sum() == 103
    u = j[h]
    first = t[h] == earliest[r[h]]
    r = r[h]
    t = t[h]
    offsets = np.array([-16, -8, 0, 8, 16, 24, 32])
    poses = np.zeros((len(h), len(offsets), 2, 14), "f")
    if team_features is not None:
        team = np.zeros((len(h), len(offsets), 10, 8), "f")
        wounded = a["v"][i[h]]
    for rid, start, _, frames, _ in rounds(d):
        ids = np.flatnonzero(r == rid)
        offset = (t[ids, None] - start + offsets).clip(0)
        left, right = np.where(offset < len(frames))
        k = ids[left]
        if team_features is not None:
            team[k, right] = frames[offset[left, right]]
        f = frames[offset[left, right, None], np.c_[v[k], u[k]]]
        poses[k, right, :, :5] = f[:, :, 2:7]
        poses[k, right, :, 5] = f[:, :, 0]
        poses[k, right, :, 11] = f[:, :, 7]
    reports = []
    alerts = []
    for col in (2, 4, 6):
        lag = offsets[col]
        x = poses[:, col]
        take = (x[:, :, 5] > 0).all(1) & (when > lag) & (hit > lag)
        now = degrees(x)
        prev = degrees(poses[:, col - 1])
        old = degrees(poses[:, col - 2])
        step = x[:, :, :3] - poses[:, col - 1, :, :3]
        gap = x[:, 1, :3] - x[:, 0, :3]
        distance = np.linalg.norm(gap, axis=1)
        closing = ((step[:, 0] - step[:, 1]) * gap).sum(1) / distance.clip(1)
        state = np.c_[u // 5, x[:, :, 5] / 100, np.log1p(distance), np.linalg.norm(step, axis=2) / 32, closing / 32]

        def focus(angle):
            return np.exp(-angle / 12)

        aim = focus(now[:, 0, 1])
        last = focus(prev[:, 0, 1])
        models = dict(
            base=state,
            aim=np.c_[state, aim],
            reverse=np.c_[state, focus(now[:, 1, 0])],
            path=np.c_[state, aim, last, focus(old[:, 0, 1])],
            prior=np.c_[state, last],
        )
        y = ordered[take]
        rr = r[take]
        print(lag, len(y), y.sum(), len(np.unique(rr)))
        for k, tr, te in folds(b, np.array([index[rid] for rid in rr])):
            assert not tr[te, np.arange(len(rr))].any()
            w = tr.astype("f") / np.bincount(rr)[rr].astype("f")
            pred = {name: fit(design[take], y, w, te) for name, design in models.items()}
            pred["uniform"] = fit(models["aim"][take], y, tr.astype("f"), te)
            pred["root"] = fit(models["aim"][take], y, np.sqrt(w), te)
            if competition is not None:
                if pose_features is not None:
                    pred["pose_features"] = pose_features(poses[take, : col + 1], lag)
                if team_features is not None:
                    pred["pose_features"] = team_features(
                        team[take, col - 1 : col + 1], v[take], u[take], wounded[take]
                    )
                competition(
                    d,
                    k,
                    int(lag),
                    rr,
                    t[take],
                    u[take],
                    v[take],
                    first[take],
                    hit[take] - lag,
                    y,
                    pred,
                    models["aim"][take],
                    tr,
                    te,
                )
                continue
            if review is not None:
                review(d, k, int(lag), rr, t[take], u[take], v[take], first[take], hit[take] - lag, y, pred)
                continue
            vals = {name: np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-8))] for name, p in pred.items()}
            for scope, mask in dict(all=rr >= 0, first=first[take]).items():
                compare(
                    reports,
                    d,
                    rr,
                    mask,
                    int(lag),
                    scope,
                    k[:-1],
                    vals,
                    [
                        ("aim", "base"),
                        ("aim", "reverse"),
                        ("aim", "prior"),
                        ("path", "aim"),
                        ("uniform", "aim"),
                        ("root", "aim"),
                    ],
                    ["brier", "log"],
                )
                if k == "strict_":
                    for name in ("base", "aim", "path", "uniform", "root"):
                        p = pred[name]
                        for cut in (0.05, 0.1, 0.2):
                            flag = mask & (p >= cut)
                            good = flag & y
                            alerts.append(
                                dict(
                                    lag=lag,
                                    scope=scope,
                                    model=name,
                                    cut=cut,
                                    n=mask.sum(),
                                    positives=y[mask].sum(),
                                    alerts=flag.sum(),
                                    hits=good.sum(),
                                    mean=p[flag].mean() if flag.any() else np.nan,
                                    lead=np.median(hit[take][good] - lag) if good.any() else np.nan,
                                )
                            )
    if review is not None or competition is not None:
        return
    for name, records in [("warning", reports), ("warningrates", alerts)]:
        pd.DataFrame(records).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main(partial(audit, detail=detail))
